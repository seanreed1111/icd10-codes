"""TF-IDF cosine-similarity retriever for ICD-10-CM codes."""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import (
    linear_kernel,  # same as cosine similarity when l2 normalized
)

from icd10_codes.knowledge_base import KnowledgeBase


@dataclass
class SearchResult:
    """A single search hit. matched_text is the description or alias that scored best."""

    rank: int
    code: str
    description: str
    score: float
    matched_text: str


@dataclass
class SearchResultWithSiblings:
    """A search hit enriched with sibling codes from the same category."""

    rank: int
    code: str
    description: str
    score: float
    matched_text: str
    category_code: str
    siblings: list[dict[str, str]] = field(default_factory=list)


class TfidfRetriever:
    """Build a TF-IDF index over each code's description and aliases; search by cosine.

    A code scores as its best-matching text (description or alias); ties go to the code
    whose description matches better.
    """

    def __init__(self, kb: KnowledgeBase) -> None:
        self._kb = kb
        self._codes: list[str] = [e.code for e in kb.entries]
        self._descriptions: list[str] = [e.description for e in kb.entries]
        # One text per description and alias, grouped by code: code i owns
        # texts[starts[i]:starts[i + 1]], and the first of them is its description.
        self._texts: list[str] = []
        starts: list[int] = []
        for entry in kb.entries:
            starts.append(len(self._texts))
            self._texts.append(entry.description)
            self._texts.extend(entry.description_aliases)
        self._starts = np.array(starts, dtype=np.int64)

        # Pre-compute category → sibling map for search_with_siblings
        self._category_siblings: dict[str, list[dict[str, str]]] = defaultdict(list)
        for entry in kb.entries:
            cat = entry.code[:3]
            self._category_siblings[cat].append(
                {"code": entry.code, "description": entry.description}
            )

        # Fit TF-IDF vectorizer on corpus
        # token_pattern=r"(?u)\b(?:\w\w+|\d)\b"  matches either:
        # - \w\w+ — two or more word characters (existing behavior)
        # - \d — a single digit character

        # So "type 1 diabetes" tokenizes as ["type", "1", "diabetes"],
        # enabling the word-level bigrams "type 1" and "1 diabetes".
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            token_pattern=r"(?u)\b(?:\w\w+|\d)\b",
        )
        self._corpus_matrix = self._vectorizer.fit_transform(self._texts)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return the *top_k* codes most similar to *query* by cosine score.

        Results are ordered by descending score. Entries with zero similarity
        are excluded, so the returned list may be shorter than *top_k*.
        """
        if top_k <= 0 or not self._codes:
            return []
        query_vec = self._vectorizer.transform([query])
        text_scores: np.ndarray = linear_kernel(query_vec, self._corpus_matrix).ravel()
        best = np.maximum.reduceat(text_scores, self._starts)
        description_scores = text_scores[self._starts]
        # Sort by best score, then by description score, both descending.
        order = np.lexsort((description_scores, best))[::-1][:top_k]
        results: list[SearchResult] = []
        for idx in order:
            if best[idx] <= 0:
                break
            start = self._starts[idx]
            end = (
                self._starts[idx + 1]
                if idx + 1 < len(self._starts)
                else len(self._texts)
            )
            matched = start + int(np.argmax(text_scores[start:end]))
            results.append(
                SearchResult(
                    rank=len(results) + 1,
                    code=self._codes[idx],
                    description=self._descriptions[idx],
                    score=round(float(best[idx]), 4),
                    matched_text=self._texts[matched],
                )
            )
        return results

    def search_with_siblings(
        self, query: str, top_k: int = 5
    ) -> list[SearchResultWithSiblings]:
        """Like :meth:`search`, but each result includes sibling codes.

        Siblings are all codes sharing the same 3-character category prefix,
        so the nurse can confirm the correct specificity level.
        """
        base_results = self.search(query, top_k)
        return [
            SearchResultWithSiblings(
                rank=r.rank,
                code=r.code,
                description=r.description,
                score=r.score,
                matched_text=r.matched_text,
                category_code=r.code[:3],
                siblings=self._category_siblings[r.code[:3]],
            )
            for r in base_results
        ]
