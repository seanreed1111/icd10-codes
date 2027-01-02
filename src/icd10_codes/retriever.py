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
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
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


# Some codes only fit a query that says so. Pregnancy (chapter 15, O codes) and newborn
# (chapter 16, P codes) codes need a pregnancy or newborn word; codes for a later encounter
# ("subsequent encounter", "sequela") need a word like "sequela" or "healing", since the
# initial encounter is the default (and open-fracture codes need "open"; see below).
# Without such a word, their scores are multiplied by
# CONTEXT_PENALTY, so "urinary tract infection" finds N39.0 before P39.3 (neonatal) and
# "fracture of hip" finds an initial-encounter code before a sequela.
CONTEXT_CHAPTER_PREFIXES = ("O", "P")
# ICD-10-CM codes a fracture not called open or closed as closed, so "open fracture"
# codes need "open" (or "compound") in the query.
OPEN_FRACTURE_WORDS = frozenset({"open", "compound"})
LATER_ENCOUNTER_WORDS = frozenset(
    {
        "aftercare",
        "healed",
        "healing",
        "late",
        "malunion",
        "nonunion",
        "sequela",
        "sequelae",
        "subsequent",
    }
)
CONTEXT_WORDS = frozenset(
    {
        "abortion",
        "antepartum",
        "birth",
        "breastfeeding",
        "cesarean",
        "childbirth",
        "delivered",
        "delivery",
        "eclampsia",
        "ectopic",
        "fetal",
        "fetus",
        "gestation",
        "gestational",
        "gravidarum",
        "infant",
        "intrapartum",
        "labor",
        "labour",
        "lactation",
        "miscarriage",
        "neonatal",
        "neonate",
        "newborn",
        "obstetric",
        "perinatal",
        "placenta",
        "placental",
        "postpartum",
        "preeclampsia",
        "pregnancy",
        "pregnant",
        "preterm",
        "puerperal",
        "puerperium",
        "trimester",
    }
)
# A cancer that spread from elsewhere, or a history of a condition rather than the
# condition itself: "kidney cancer" is C64.9, not "Family history of malignant neoplasm of
# kidney".
SECONDARY_WORDS = frozenset(
    {"metastases", "metastasis", "metastatic", "secondary", "spread"}
)
# Codes whose description holds one of these need one of the words beside it. Without them
# ICD-10-CM's default is another code: the initial encounter, a closed fracture, an
# accident (when the intent isn't given) and a cancer that isn't in remission.
NEEDS_A_WORD: tuple[tuple[re.Pattern[str], frozenset[str]], ...] = (
    (re.compile(r"subsequent encounter|sequela$"), LATER_ENCOUNTER_WORDS),
    (re.compile(r"open fracture"), OPEN_FRACTURE_WORDS),
    (
        re.compile(r"(?<!not specified as )\brecurrent\b"),
        frozenset({"again", "recurrent", "recurring", "relapse", "repeated"}),
    ),
    (re.compile(r"\bin (?:\w+ )?remission"), frozenset({"remission"})),
    (re.compile(r"\bin relapse"), frozenset({"relapse", "relapsed"})),
    (re.compile(r"\bassault\b"), frozenset({"assault", "assaulted", "attacked"})),
    (
        re.compile(r"intentional self-harm"),
        frozenset({"harm", "intentional", "self", "suicidal", "suicide"}),
    ),
    (re.compile(r"\bundetermined\b"), frozenset({"undetermined"})),
    (re.compile(r"^secondary malignant"), SECONDARY_WORDS),
    (re.compile(r"^family history"), frozenset({"family", "familial"})),
    (
        re.compile(r"^personal history"),
        frozenset({"history", "hx", "past", "personal", "previous"}),
    ),
)
CONTEXT_PENALTY = 0.8


def words_needed(description: str) -> list[frozenset[str]]:
    """For each detail in a description that a query must ask for, the words that do."""
    lowered = description.lower()
    return [words for pattern, words in NEEDS_A_WORD if pattern.search(lowered)]


NEGATORS = frozenset({"without", "no", "not", "nor"})
_LIST_JOINERS = frozenset({"or", "and"})


def split_negated(text: str) -> tuple[frozenset[str], frozenset[str]]:
    """(positive words, negated words) of a text, lower case, stop words left out.

    A word is negated when it follows "without", "no", "not" or "nor", directly or
    through a list joined by "or"/"and": "without cholangitis or cholecystitis" negates
    both. Any other word ends the negation.
    """
    positive: set[str] = set()
    negated: set[str] = set()
    negating = False
    after_negated = False
    for word in _WORD.findall(text.lower()):
        if word in NEGATORS:
            negating, after_negated = True, False
        elif word in _LIST_JOINERS:
            negating = negating or after_negated
        elif negating:
            negated.add(word)
            negating = word in ENGLISH_STOP_WORDS  # "without the X" keeps going
            after_negated = not negating
        else:
            positive.add(word)
            after_negated = False
    return (
        frozenset(positive) - ENGLISH_STOP_WORDS,
        frozenset(negated) - ENGLISH_STOP_WORDS,
    )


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


class Match(Protocol):
    """What a result matched on: both result classes have it."""

    @property
    def description(self) -> str: ...

    @property
    def matched_text(self) -> str: ...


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

    def is_good_match(self, query: str, top: Match) -> bool:
        """Whether a search's first result answers the query, or only shares a word."""
        ...

    def save(self, directory: Path) -> None: ...


def singular(word: str) -> str:
    """A lower-case word without its plural ending: "gallstones", "cavities", "eyes".

    Words ending in -is, -us or -ss ("cholelithiasis", "calculus") keep their "s".
    """
    if len(word) > 4 and word.endswith("ies"):
        return f"{word[:-3]}y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("is", "us", "ss")):
        return word[:-1]
    return word


# A first result is a good match when the words of the query that it holds make up at
# least this share of the query's weight, each word weighing as much as it is rare (its
# IDF). Chosen on everyday phrases that are not in the repository's benchmark; see
# README.md, "No good match".
GOOD_MATCH_SHARE = 0.55
_SAME_START = 5  # "bloody" and "bleeding" differ, "dizzy" and "dizziness" don't


class WordWeights:
    """How much each word says: its IDF over the index's texts, the most if it's in none."""

    def __init__(self, frequency: dict[str, float], texts: int) -> None:
        self._texts = max(texts, 1)
        self._frequency = frequency

    def _weight(self, word: str) -> float:
        return math.log1p(self._texts / max(self._frequency.get(word, 0.0), 1.0))

    def share_matched(self, query: str, top: Match) -> float:
        """The share of the query's weight on words that the result holds, 0 to 1.

        A word counts in another form too: singular or plural, or with the same first
        letters ("dizzy" in "dizziness").
        """
        found = {
            singular(w) for w in content_words(f"{top.matched_text} {top.description}")
        }
        starts = {w[:_SAME_START] for w in found if len(w) >= _SAME_START}
        words = content_words(query)
        total = sum(map(self._weight, words))
        matched = sum(
            self._weight(w)
            for w in words
            if singular(w) in found or w[:_SAME_START] in starts
        )
        return matched / total if total else 0.0


_HYPHENATED = re.compile(r"(?<![\w-])([^\W\d_]{2,})-([^\W\d_]{2,})(?![\w-])")


def hyphenated_spellings(texts: Iterable[str]) -> dict[str, str]:
    """Words the texts write with a hyphen, by their spelling without one.

    "Pre-eclampsia" gives {"preeclampsia": "pre-eclampsia"}.
    """
    found: dict[str, str] = {}
    for text in texts:
        if "-" in text:
            for first, second in _HYPHENATED.findall(text.lower()):
                found.setdefault(first + second, f"{first}-{second}")
    return found


class TypoCorrector:
    """Replace a query word the index doesn't know with the word it was meant to be.

    A word the index spells with a hyphen gets that spelling ("preeclampsia" becomes
    "pre-eclampsia"), and a plural in -ies its singular ("allergies"). Otherwise a
    misspelled word is replaced with the index word one edit away, but only when all of
    these hold, so real words the index happens not to contain are left alone:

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
        hyphenated: dict[str, str] | None = None,
    ) -> None:
        self._known = vocabulary | set(stop_words)
        self._sorted = sorted(vocabulary)
        self._choices = [w for w in self._sorted if len(w) >= self.MIN_LENGTH - 1]
        self._frequency = frequency or {}
        self._hyphenated = hyphenated or {}

    def _starts_a_known_word(self, word: str) -> bool:
        i = bisect.bisect_left(self._sorted, word)
        return i < len(self._sorted) and self._sorted[i].startswith(word)

    def _fix(self, lowered: str) -> str | None:
        if lowered not in self._known and lowered in self._hyphenated:
            return self._hyphenated[lowered]
        if lowered not in self._known and lowered.endswith("ies"):
            singular = f"{lowered[:-3]}y"
            if singular in self._known:
                return singular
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
        def fix(match: re.Match[str]) -> str:
            fixed = self._fix(match.group(0).lower())
            return match.group(0) if fixed is None else fixed

        return re.sub(r"\w+", fix, query)


class CodeBook:
    """Each code's description and the codes in its category, for building results."""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.descriptions = {e.code: e.description for e in kb.entries}
        self.siblings: dict[str, list[dict[str, str]]] = defaultdict(list)
        for e in kb.entries:
            self.siblings[e.code[:3]].append(
                {"code": e.code, "description": e.description}
            )

    def put_first(
        self, results: list[SearchResult], code: str, matched_text: str, top_k: int
    ) -> list[SearchResult]:
        """The results with this code moved (or added) to the front, top_k at most."""
        first = SearchResult(
            rank=1,
            code=code,
            description=self.descriptions[code],
            score=results[0].score if results else 0.0,
            matched_text=matched_text,
        )
        rest = [r for r in results if r.code != code][: top_k - 1]
        return [first, *(replace(r, rank=i) for i, r in enumerate(rest, start=2))]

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
        self.hyphenated = hyphenated_spellings(self.texts)
        self.description_words = [content_words(d) for d in self.descriptions]
        self.is_unspecified = [
            "unspecified" in d.lower() or d.lower().endswith(" nos")
            for d in self.descriptions
        ]
        # For each word: the codes whose description says it, and those whose description
        # says it after "without"/"no" (used to spot a code that contradicts the query).
        positive_codes: dict[str, list[int]] = defaultdict(list)
        negated_codes: dict[str, list[int]] = defaultdict(list)
        for i, description in enumerate(self.descriptions):
            positive, negated = split_negated(description)
            for word in positive:
                positive_codes[word].append(i)
            for word in negated:
                negated_codes[word].append(i)
        self.positive_codes = {w: np.array(v) for w, v in positive_codes.items()}
        self.negated_codes = {w: np.array(v) for w, v in negated_codes.items()}
        self.needs_context = np.array(
            [c.startswith(CONTEXT_CHAPTER_PREFIXES) for c in self.codes], dtype=bool
        )
        lowered = [d.lower() for d in self.descriptions]
        self.needs_a_word = [
            (words, np.array([bool(pattern.search(d)) for d in lowered], dtype=bool))
            for pattern, words in NEEDS_A_WORD
        ]
        self.with_siblings = CodeBook(kb).with_siblings

    def rank(
        self, text_scores: np.ndarray, top_k: int, query: str = ""
    ) -> list[SearchResult]:
        if top_k <= 0 or not self.codes:
            return []
        best = np.maximum.reduceat(text_scores, self.starts)
        query_words = content_words(query)
        if not query_words & CONTEXT_WORDS:
            best = np.where(self.needs_context, best * CONTEXT_PENALTY, best)
        for words, flagged in self.needs_a_word:
            if not query_words & words:
                best = np.where(flagged, best * CONTEXT_PENALTY, best)
        # A description that says "without" a word the query asks for (or "with" one it
        # rules out) contradicts it: "cholelithiasis with cholecystitis" should not find
        # "Calculus of gallbladder without cholecystitis" first.
        query_positive, query_negated = split_negated(query)
        contradicted = [
            *(self.negated_codes[w] for w in query_positive if w in self.negated_codes),
            *(
                self.positive_codes[w]
                for w in query_negated
                if w in self.positive_codes
            ),
        ]
        is_contradicted = np.zeros(len(best), dtype=bool)
        if contradicted:
            is_contradicted[np.concatenate(contradicted)] = True
            best = np.where(is_contradicted, best * CONTEXT_PENALTY, best)
        description_scores = text_scores[self.starts]
        top = float(best.max())
        if top <= 0:
            return []
        # Codes within NEAR_TIE of the top score go first: those that don't contradict the
        # query, then in general-code order. The rest follow by best score, then
        # description score.
        leaders = np.flatnonzero(best >= top * (1 - NEAR_TIE))
        leaders_sorted = sorted(
            leaders.tolist(),
            key=lambda i: (
                not is_contradicted[i],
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


class TfidfRetriever:
    """TF-IDF over word 1- and 2-grams (English stop words removed), scored by cosine.

    correct_words are words the typo corrector leaves alone though no text has them.
    """

    name: ClassVar[str] = "tfidf"

    def __init__(
        self,
        kb: KnowledgeBase,
        *,
        vectorizer: TfidfVectorizer | None = None,
        matrix: scipy.sparse.csr_matrix | None = None,
        correct_words: frozenset[str] = frozenset(),
    ) -> None:
        self._texts = _CodeTexts(kb)
        if vectorizer is None or matrix is None:
            vectorizer = self._new_vectorizer()
            matrix = vectorizer.fit_transform(self._texts.texts)
        self._vectorizer = vectorizer
        self._matrix = matrix
        words = {t: i for t, i in vectorizer.vocabulary_.items() if " " not in t}
        # How many texts hold each word, from scikit-learn's smoothed IDF.
        count = len(self._texts.texts)
        frequency = {
            t: (1 + count) / math.exp(float(vectorizer.idf_[i]) - 1) - 1
            for t, i in words.items()
        }
        self._weights = WordWeights(frequency, count)
        self._typos = TypoCorrector(
            set(words),
            ENGLISH_STOP_WORDS | correct_words,
            frequency,
            self._texts.hyphenated,
        )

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

    def is_good_match(self, query: str, top: Match) -> bool:
        share = self._weights.share_matched(self.correct_query(query), top)
        return share >= GOOD_MATCH_SHARE

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        scipy.sparse.save_npz(directory / "matrix.npz", self._matrix)
        vocabulary = {term: int(i) for term, i in self._vectorizer.vocabulary_.items()}
        (directory / "vocabulary.json").write_text(
            json.dumps(vocabulary), encoding="utf-8"
        )
        np.save(directory / "idf.npy", self._vectorizer.idf_, allow_pickle=False)

    @classmethod
    def load(
        cls,
        directory: Path,
        kb: KnowledgeBase,
        correct_words: frozenset[str] = frozenset(),
    ) -> "TfidfRetriever":
        vocabulary = json.loads(
            (directory / "vocabulary.json").read_text(encoding="utf-8")
        )
        vectorizer = cls._new_vectorizer(vocabulary)
        vectorizer.idf_ = np.load(directory / "idf.npy", allow_pickle=False)
        matrix = scipy.sparse.load_npz(directory / "matrix.npz").tocsr()
        return cls(
            kb, vectorizer=vectorizer, matrix=matrix, correct_words=correct_words
        )


class Bm25Retriever:
    """BM25 (Lucene variant, k1=1.5, b=0.75) over single words, with bm25s.

    Stop words are the English list minus with, without, not, no and nor, which change
    a code's meaning. correct_words are words the typo corrector leaves alone though no
    text has them.
    """

    name: ClassVar[str] = "bm25"
    K1 = 1.5
    B = 0.75

    def __init__(
        self,
        kb: KnowledgeBase,
        *,
        model: bm25s.BM25 | None = None,
        correct_words: frozenset[str] = frozenset(),
    ) -> None:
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
        self._weights = WordWeights(frequency, len(self._texts.texts))
        self._typos = TypoCorrector(
            self._vocabulary,
            ENGLISH_STOP_WORDS | correct_words,
            frequency,
            self._texts.hyphenated,
        )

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

    def is_good_match(self, query: str, top: Match) -> bool:
        share = self._weights.share_matched(self.correct_query(query), top)
        return share >= GOOD_MATCH_SHARE

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._model.save(str(directory), allow_pickle=False)

    @classmethod
    def load(
        cls,
        directory: Path,
        kb: KnowledgeBase,
        correct_words: frozenset[str] = frozenset(),
    ) -> "Bm25Retriever":
        model = bm25s.BM25.load(str(directory), allow_pickle=False)
        return cls(kb, model=model, correct_words=correct_words)
