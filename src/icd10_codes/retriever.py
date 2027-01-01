"""Retrievers for ICD-10-CM codes: BM25 (the default) and TF-IDF, behind one Protocol.

Both index one text per code description and per alias (see synonyms.py). A code scores
as its best-matching text, ties go to the code whose description matches better, and
each result says which text matched.

A fitted index can be saved to a folder and loaded back without pickle: TF-IDF as a
sparse .npz matrix plus its vocabulary (JSON) and IDF weights (.npy), BM25 in bm25s's
own format (JSON and .npy arrays). index_cache.py decides when to rebuild.
"""

import bisect
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Protocol

import bm25s
import numpy as np
import scipy.sparse
from rapidfuzz import process
from rapidfuzz.distance import OSA
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import (
    linear_kernel,  # same as cosine similarity when l2 normalized
)

from icd10_codes.knowledge_base import KnowledgeBase

# Two or more word characters, or a single digit, so "type 1" and "type 2" differ.
TOKEN_PATTERN = r"(?u)\b(?:\w\w+|\d)\b"
# English stop words, minus the words that change an ICD-10-CM code's meaning
# ("with ascites" vs "without ascites"). BM25 uses this list.
MEANINGFUL_WORDS = frozenset({"with", "without", "not", "no", "nor"})
BM25_STOP_WORDS = sorted(ENGLISH_STOP_WORDS - MEANINGFUL_WORDS)

# General-code ranking: among codes scoring within NEAR_TIE of the best, put first the one
# whose description adds the fewest words the query didn't ask for. Words that say "no
# detail" (unspecified, NOS, without complications) don't count as added detail. Then an
# "unspecified" code whose description holds every query word goes ahead of its siblings,
# so "appendicitis" finds K37 (unspecified appendicitis) before K36 (other appendicitis).
# It only reorders codes that nearly tie: "asthma" still finds J45.998 (other asthma),
# which outscores J45.909 by more than NEAR_TIE.
NEAR_TIE = 0.05
FILLER_WORDS = frozenset(
    {
        "unspecified",
        "uncomplicated",
        "nos",
        "without",
        "complications",
        "complication",
        "elsewhere",
        "classified",
        "not",
        "site",
        "part",
    }
)
_WORD = re.compile(TOKEN_PATTERN)


def content_words(text: str) -> frozenset[str]:
    """Lower-cased words of a text, without English stop words."""
    return frozenset(_WORD.findall(text.lower())) - ENGLISH_STOP_WORDS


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


class Retriever(Protocol):
    """Anything that ranks codes for a phrase."""

    @property
    def name(self) -> str:
        """Short name of the ranking method ("bm25", "tfidf"), used for its index folder."""
        ...

    def correct_query(self, query: str) -> str: ...

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]: ...

    def search_with_siblings(
        self, query: str, top_k: int = 5
    ) -> list[SearchResultWithSiblings]: ...

    def save(self, directory: Path) -> None: ...


class TypoCorrector:
    """Replace a misspelled query word with the index word one edit away.

    A word is corrected only when all of these hold, so real words the index happens not
    to contain are left alone:

    - it has 5 or more letters and is neither an index word nor a stop word;
    - it is not the start of an index word (so "strep" stays, not "step");
    - an index word is one edit away (a letter added, dropped, changed, or two
      neighbouring letters swapped: rapidfuzz's optimal string alignment distance).

    When several index words are one edit away, it prefers, in order: the plural or
    singular form ("fibroid" for "fibroids"); a word with the same letters, as when two
    letters are swapped ("throat" for "thorat", not "thorax"); then the word found in
    more index texts.
    """

    MIN_LENGTH = 5

    def __init__(
        self,
        vocabulary: set[str],
        stop_words: Iterable[str] = (),
        frequency: dict[str, float] | None = None,
    ) -> None:
        self._known = vocabulary | set(stop_words)
        self._sorted = sorted(vocabulary)
        self._choices = [w for w in self._sorted if len(w) >= self.MIN_LENGTH - 1]
        self._frequency = frequency or {}

    def _starts_a_known_word(self, word: str) -> bool:
        i = bisect.bisect_left(self._sorted, word)
        return i < len(self._sorted) and self._sorted[i].startswith(word)

    def _fix(self, lowered: str) -> str | None:
        if (
            len(lowered) < self.MIN_LENGTH
            or lowered in self._known
            or self._starts_a_known_word(lowered)
        ):
            return None
        candidates = [
            match
            for match, _, _ in process.extract(
                lowered, self._choices, scorer=OSA.distance, score_cutoff=1, limit=None
            )
        ]
        if not candidates:
            return None
        letters = sorted(lowered)
        return max(
            candidates,
            key=lambda c: (
                c.startswith(lowered) or lowered.startswith(c),
                sorted(c) == letters,
                self._frequency.get(c, 0.0),
                c,
            ),
        )

    def corrections(self, query: str) -> list[tuple[str, str]]:
        """Each (misspelled word, replacement) in the query, in order."""
        out = []
        for word in re.findall(r"\w+", query):
            fixed = self._fix(word.lower())
            if fixed is not None:
                out.append((word, fixed))
        return out

    def correct(self, query: str) -> str:
        def replace(match: re.Match[str]) -> str:
            fixed = self._fix(match.group(0).lower())
            return match.group(0) if fixed is None else fixed

        return re.sub(r"\w+", replace, query)


class _CodeTexts:
    """Each code's description and aliases as one flat list, grouped by code.

    Code i owns texts[starts[i]:starts[i + 1]], and the first of them is its description.
    """

    def __init__(self, kb: KnowledgeBase) -> None:
        self.codes: list[str] = [e.code for e in kb.entries]
        self.descriptions: list[str] = [e.description for e in kb.entries]
        self.texts: list[str] = []
        starts: list[int] = []
        for entry in kb.entries:
            starts.append(len(self.texts))
            self.texts.append(entry.description)
            self.texts.extend(entry.description_aliases)
        self.starts = np.array(starts, dtype=np.int64)
        self.description_words = [content_words(d) for d in self.descriptions]
        self.is_unspecified = [
            "unspecified" in d.lower() or d.lower().endswith(" nos")
            for d in self.descriptions
        ]
        self.siblings: dict[str, list[dict[str, str]]] = defaultdict(list)
        for entry in kb.entries:
            self.siblings[entry.code[:3]].append(
                {"code": entry.code, "description": entry.description}
            )

    def rank(
        self, text_scores: np.ndarray, top_k: int, query: str = ""
    ) -> list[SearchResult]:
        if top_k <= 0 or not self.codes:
            return []
        best = np.maximum.reduceat(text_scores, self.starts)
        description_scores = text_scores[self.starts]
        top = float(best.max())
        if top <= 0:
            return []
        # Codes within NEAR_TIE of the top score go first, in general-code order; the
        # rest follow by best score, then description score.
        leaders = np.flatnonzero(best >= top * (1 - NEAR_TIE))
        query_words = content_words(query)
        leaders_sorted = sorted(
            leaders.tolist(),
            key=lambda i: (
                -len(self.description_words[i] - query_words - FILLER_WORDS),
                bool(
                    self.is_unspecified[i] and query_words <= self.description_words[i]
                ),
                description_scores[i],
                best[i],
            ),
            reverse=True,
        )
        rest = np.ones(len(best), dtype=bool)
        rest[leaders] = False
        rest_idx = np.flatnonzero(rest & (best > 0))
        rest_order = rest_idx[
            np.lexsort((description_scores[rest_idx], best[rest_idx]))[::-1]
        ]
        order = [*leaders_sorted, *rest_order[: max(top_k - len(leaders_sorted), 0)]]
        results: list[SearchResult] = []
        for idx in order[:top_k]:
            start = self.starts[idx]
            end = (
                self.starts[idx + 1] if idx + 1 < len(self.starts) else len(self.texts)
            )
            matched = start + int(np.argmax(text_scores[start:end]))
            results.append(
                SearchResult(
                    rank=len(results) + 1,
                    code=self.codes[idx],
                    description=self.descriptions[idx],
                    score=round(float(best[idx]), 4),
                    matched_text=self.texts[matched],
                )
            )
        return results

    def with_siblings(
        self, results: list[SearchResult]
    ) -> list[SearchResultWithSiblings]:
        """Add every code sharing each result's 3-character category."""
        return [
            SearchResultWithSiblings(
                rank=r.rank,
                code=r.code,
                description=r.description,
                score=r.score,
                matched_text=r.matched_text,
                category_code=r.code[:3],
                siblings=self.siblings[r.code[:3]],
            )
            for r in results
        ]


class TfidfRetriever:
    """TF-IDF over word 1- and 2-grams (English stop words removed), scored by cosine."""

    name: ClassVar[str] = "tfidf"

    def __init__(
        self,
        kb: KnowledgeBase,
        *,
        vectorizer: TfidfVectorizer | None = None,
        matrix: scipy.sparse.csr_matrix | None = None,
    ) -> None:
        self._texts = _CodeTexts(kb)
        if vectorizer is None or matrix is None:
            vectorizer = self._new_vectorizer()
            matrix = vectorizer.fit_transform(self._texts.texts)
        self._vectorizer = vectorizer
        self._matrix = matrix
        words = {t: i for t, i in vectorizer.vocabulary_.items() if " " not in t}
        # A lower IDF means the word is in more texts.
        frequency = {t: -float(vectorizer.idf_[i]) for t, i in words.items()}
        self._typos = TypoCorrector(set(words), ENGLISH_STOP_WORDS, frequency)

    def correct_query(self, query: str) -> str:
        """The query with misspelled words replaced, as the search will run it."""
        return self._typos.correct(query)

    @staticmethod
    def _new_vectorizer(vocabulary: dict[str, int] | None = None) -> TfidfVectorizer:
        return TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            token_pattern=TOKEN_PATTERN,
            vocabulary=vocabulary,
        )

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return up to *top_k* codes by cosine score; codes scoring 0 are left out."""
        corrected = self.correct_query(query)
        query_vec = self._vectorizer.transform([corrected])
        text_scores: np.ndarray = linear_kernel(query_vec, self._matrix).ravel()
        return self._texts.rank(text_scores, top_k, corrected)

    def search_with_siblings(
        self, query: str, top_k: int = 5
    ) -> list[SearchResultWithSiblings]:
        return self._texts.with_siblings(self.search(query, top_k))

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        scipy.sparse.save_npz(directory / "matrix.npz", self._matrix)
        vocabulary = {term: int(i) for term, i in self._vectorizer.vocabulary_.items()}
        (directory / "vocabulary.json").write_text(
            json.dumps(vocabulary), encoding="utf-8"
        )
        np.save(directory / "idf.npy", self._vectorizer.idf_, allow_pickle=False)

    @classmethod
    def load(cls, directory: Path, kb: KnowledgeBase) -> "TfidfRetriever":
        vocabulary = json.loads(
            (directory / "vocabulary.json").read_text(encoding="utf-8")
        )
        vectorizer = cls._new_vectorizer(vocabulary)
        vectorizer.idf_ = np.load(directory / "idf.npy", allow_pickle=False)
        matrix = scipy.sparse.load_npz(directory / "matrix.npz").tocsr()
        return cls(kb, vectorizer=vectorizer, matrix=matrix)


class Bm25Retriever:
    """BM25 (Lucene variant, k1=1.5, b=0.75) over single words, with bm25s.

    Stop words are the English list minus with, without, not, no and nor, which change
    a code's meaning.
    """

    name: ClassVar[str] = "bm25"
    K1 = 1.5
    B = 0.75

    def __init__(self, kb: KnowledgeBase, *, model: bm25s.BM25 | None = None) -> None:
        self._texts = _CodeTexts(kb)
        if model is None:
            tokens = bm25s.tokenize(
                self._texts.texts,
                token_pattern=TOKEN_PATTERN,
                stopwords=BM25_STOP_WORDS,
                show_progress=False,
            )
            model = bm25s.BM25(k1=self.K1, b=self.B, method="lucene")
            model.index(tokens, show_progress=False)
        self._model = model
        self._vocabulary: set[str] = set(model.vocab_dict)
        # Number of texts holding each word: the length of its column in the index
        # (bm25s stores only each column's start, so the last one ends at the data's end).
        starts = np.asarray(model.scores["indptr"])
        ends = np.append(starts[1:], np.asarray(model.scores["data"]).size)
        frequency = {
            word: float(ends[i] - starts[i]) for word, i in model.vocab_dict.items()
        }
        self._typos = TypoCorrector(self._vocabulary, ENGLISH_STOP_WORDS, frequency)

    def correct_query(self, query: str) -> str:
        """The query with misspelled words replaced, as the search will run it."""
        return self._typos.correct(query)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return up to *top_k* codes by BM25 score; codes scoring 0 are left out."""
        corrected = self.correct_query(query)
        words = bm25s.tokenize(
            [corrected],
            token_pattern=TOKEN_PATTERN,
            stopwords=BM25_STOP_WORDS,
            return_ids=False,
            show_progress=False,
        )[0]
        known = [w for w in words if w in self._vocabulary]
        if not known:
            return []
        text_scores = np.asarray(self._model.get_scores(known), dtype=np.float64)
        return self._texts.rank(text_scores, top_k, corrected)

    def search_with_siblings(
        self, query: str, top_k: int = 5
    ) -> list[SearchResultWithSiblings]:
        return self._texts.with_siblings(self.search(query, top_k))

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._model.save(str(directory), allow_pickle=False)

    @classmethod
    def load(cls, directory: Path, kb: KnowledgeBase) -> "Bm25Retriever":
        model = bm25s.BM25.load(str(directory), allow_pickle=False)
        return cls(kb, model=model)
