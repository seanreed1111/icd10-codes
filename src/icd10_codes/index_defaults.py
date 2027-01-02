"""The CDC Alphabetic Index's own default code for a term, put first in search results.

Coders look a term up in the Index and take the code it gives: "Asthma, asthmatic" gives
J45.909, "Appendicitis" gives K37, and "Cholelithiasis" says "see Calculus, gallbladder",
which gives K80.20. This module turns those entries into a map from a term's words to its
one default code, and DefaultFirstRetriever puts that code first when a query's words
match a term exactly.

How a term becomes a key:

- its text, and its lookup form (the main term cut to its first part, so "Asthma,
  asthmatic" also gives "Asthma"), are reduced to lower-case content words, with a
  plural "s" dropped ("gallstones" and "gallstone" match);
- "see" references, and a "see also" when a term has nothing else, are followed to their
  code (index_references.py);
- a code that isn't billable is replaced by the one billable code under it that adds no
  detail (H10.02- becomes H10.029, S72.00- becomes S72.009A); when there is no such code,
  the term is skipped;
- each form of a title's words gives a key of its own, so "myocardial infarction" matches
  "Infarct, infarction, myocardium, myocardial";
- a key that leads to more than one code is ambiguous and dropped;
- a term's nonessential modifiers (the parenthesized words the Index marks as optional)
  give extra keys, so "urinary tract infection" matches "Infection, urinary (tract)".
  Those keys only fill gaps and never override a key made from a term's own words.

Index terms held out for the lookup benchmark are left out, along with any key that
equals a held-out term's key, so they can't leak into the ranking.
"""

import bisect
import itertools
import math
import re
from pathlib import Path

import polars as pl

from icd10_codes.cdc_files import CODE_COLUMN, read_index_entries
from icd10_codes.index_references import IndexReferences, word_forms
from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.retriever import (
    CodeBook,
    Retriever,
    SearchResult,
    SearchResultWithSiblings,
)

# A subterm that gives the code for its parent term with no more detail: "Cancer" has no code
# of its own, only "Cancer, unspecified site".
UNSPECIFIED_SUBTERMS = frozenset({"unspecified", "unspecified site"})
MAX_WORD_FORMS = 64  # skip a term with more combinations of word forms than this

# Words that join a term's parts without changing its meaning. Unlike the English stop
# words, single letters ("Influenza, A") and "with"/"without" are kept.
JOINING_WORDS = frozenset(
    {"of", "the", "and", "or", "in", "to", "by", "for", "on", "an", "nos"}
)


def term_key(text: str) -> str:
    """Sorted words of a term or query, lower case, plural "s" dropped.

    "Gallstones" and "gallstone" give "gallstone"; words ending in -is, -us or -ss
    ("cholelithiasis", "calculus") keep their "s".
    """
    words = set()
    for word in re.findall(r"\w+", text.lower()):
        if word in JOINING_WORDS:
            continue
        if (
            len(word) > 4
            and word.endswith("s")
            and not word.endswith(("is", "us", "ss"))
        ):
            word = word[:-1]
        words.add(word)
    return " ".join(sorted(words))


_OPEN_OR_LATER = re.compile(r"open fracture|subsequent encounter|sequela", re.I)


def _default_billable(
    code: str, billable: list[str], descriptions: dict[str, str]
) -> str | None:
    """The code itself if billable, else the one code under it that adds no detail.

    Codes for a later encounter or an open fracture are set aside first, since ICD-10-CM
    takes the initial encounter and a closed fracture unless told otherwise. Of the rest it
    is the only one left, or the one that says "unspecified" most often: S72.00- (fracture
    of neck of femur) becomes S72.009A, "unspecified part of neck of unspecified femur".
    None when two codes tie.
    """
    if code in descriptions:
        return code
    start = bisect.bisect_left(billable, code)
    children = []
    for candidate in billable[start:]:
        if not candidate.startswith(code):
            break
        children.append(candidate)
    unspecified = [c for c in children if "unspecified" in descriptions[c].lower()]
    if len(unspecified) == 1:
        return unspecified[0]
    usual = [c for c in children if not _OPEN_OR_LATER.search(descriptions[c])]
    if len(usual) == 1:
        return usual[0]
    counts = {c: descriptions[c].lower().count("unspecified") for c in usual}
    most = max(counts.values(), default=0)
    best = [c for c, n in counts.items() if n == most]
    return best[0] if most > 0 and len(best) == 1 else None


def _other_forms(titles: list[str]) -> list[str]:
    """The term written with each form of its words.

    "Infarct, infarction" > "myocardium, myocardial" gives "Infarction myocardial" among
    others. Empty when no title has other forms, or too many do.
    """
    forms = [word_forms(t) for t in titles]
    if not 1 < math.prod(len(f) for f in forms) <= MAX_WORD_FORMS:
        return []
    return [" ".join(words) for words in itertools.product(*forms)]


def build_index_defaults(
    index_xml: Path,
    codes: pl.DataFrame,
    held_out: frozenset[str] | set[str] = frozenset(),
) -> pl.DataFrame:
    """Columns key, ICD10-CM-CODE and term: one default code per unambiguous key."""
    descriptions = dict(zip(codes[CODE_COLUMN], codes["description"], strict=True))
    billable = sorted(descriptions)
    entries = read_index_entries(index_xml)
    references = IndexReferences(entries)
    held_out_keys = {term_key(t) for t in held_out}

    # Four layers of keys, each filling only the gaps of the ones before it: the term's
    # own words; those plus one nonessential modifier ("Infection, urinary (tract)" gives
    # "infection tract urinary"); and other forms of its words, with and without a
    # modifier, or its parent's words when it is the parent's "unspecified site"; and the
    # own words of a term that has only a "see also", the Index's weakest pointer. A later
    # layer never replaces or blocks a key of an earlier one.
    layers: list[dict[str, dict[str, str]]] = [{}, {}, {}, {}]

    def add(layer: int, text: str, code: str, label: str) -> None:
        key = term_key(text)
        if key and key not in held_out_keys:
            layers[layer].setdefault(key, {}).setdefault(code, label)

    for term, code, see, see_also, lookup, titles, modifiers in entries.select(
        "term", CODE_COLUMN, "see", "see_also", "lookup", "titles", "modifiers"
    ).iter_rows():
        if term.lower() in held_out:
            continue
        raw = code or references.code_for(see or see_also)
        default = raw and _default_billable(raw, billable, descriptions)
        if not default:
            continue
        if not code and not see:
            add(3, term, default, term)
            add(3, lookup, default, term)
            continue
        for text in (term, lookup):
            add(0, text, default, term)
            for modifier in modifiers:
                add(1, f"{text} {modifier}", default, f"{term} ({modifier})")
        if titles[-1].lower() in UNSPECIFIED_SUBTERMS:
            add(2, lookup.removesuffix(titles[-1]), default, term)
        for text in _other_forms(titles):
            add(2, text, default, term)
            for modifier in modifiers:
                add(2, f"{text} {modifier}", default, f"{term} ({modifier})")

    found: dict[str, dict[str, str]] = {}
    for layer in layers:
        for key, by_code in layer.items():
            found.setdefault(key, by_code)
    rows = [
        (key, *next(iter(by_code.items())))
        for key, by_code in sorted(found.items())
        if len(by_code) == 1
    ]
    return pl.DataFrame(
        rows,
        schema={"key": pl.String, CODE_COLUMN: pl.String, "term": pl.String},
        orient="row",
    )


class DefaultFirstRetriever:
    """Wraps a retriever: when a query's words match an Index term, its code goes first.

    The words as typed are tried before the wrapped retriever's correction of them, so the
    Index's own "Attack, heart" decides before the everyday word list does. The rest of the
    results keep the wrapped retriever's order. The default result's matched_text is the
    Index term, with " (CDC Index default)" after it.
    """

    SUFFIX = " (CDC Index default)"

    def __init__(
        self, inner: Retriever, kb: KnowledgeBase, defaults: pl.DataFrame
    ) -> None:
        self._inner = inner
        self._book = CodeBook(kb)
        self._defaults = {
            key: (code, term)
            for key, code, term in defaults.select(
                "key", CODE_COLUMN, "term"
            ).iter_rows()
            if code in self._book.descriptions
        }

    @property
    def name(self) -> str:
        return self._inner.name

    def correct_query(self, query: str) -> str:
        return self._inner.correct_query(query)

    def default_for(self, query: str) -> tuple[str, str] | None:
        """The (code, Index term) that the query's words match, if any."""
        return self._defaults.get(term_key(query)) or self._defaults.get(
            term_key(self.correct_query(query))
        )

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        results = self._inner.search(query, top_k)
        found = self.default_for(query)
        if found is None or top_k <= 0:
            return results
        code, term = found
        return self._book.put_first(results, code, term + self.SUFFIX, top_k)

    def search_with_siblings(
        self, query: str, top_k: int = 5
    ) -> list[SearchResultWithSiblings]:
        return self._book.with_siblings(self.search(query, top_k))

    def save(self, directory: Path) -> None:
        self._inner.save(directory)
