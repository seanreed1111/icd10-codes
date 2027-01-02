"""Family-history codes for "family history of X", by the CDC's own ranges.

ICD-10-CM has 63 family-history codes (Z80 to Z84), and the tabular list says which
conditions each one covers: under Z82.4, "Conditions classifiable to I00-I5A, I65-I99".
Searching for the words "family history of hypertension" can't find Z82.49, because that
code never says "hypertension". FamilyHistoryRetriever looks up the condition on its own
instead (I10), then puts first the family-history code whose range holds it.

An Index term for the whole phrase ("History, family, diabetes mellitus") still wins, and
a condition no range covers, such as a pregnancy complication, gets Z84.89 (other
specified conditions), the Index's "History, family, disease or disorder, specified NEC".
"""

import re
from pathlib import Path

import polars as pl

from icd10_codes.cdc_files import CODE_COLUMN, read_tabular_inclusion_terms
from icd10_codes.index_defaults import DefaultFirstRetriever, term_key
from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.retriever import (
    CodeBook,
    Match,
    SearchResult,
    SearchResultWithSiblings,
)

FAMILY_HISTORY_CATEGORIES = ("Z80", "Z81", "Z82", "Z83", "Z84")
OTHER_CONDITIONS_CODE = "Z8489"
_CLASSIFIABLE = re.compile(r"conditions classifiable (?:to|elsewhere in) (.+)", re.I)
_RANGE = re.compile(r"([A-Z]\d[\dA-Z])[\d.\-A-Z]*?(?:-([A-Z]\d[\dA-Z]))?(?=[,;.\s]|$)")
_FAMILY_HISTORY = re.compile(
    r"\b(?:family|familial) (?:medical )?(?:history|hx)\b(?: of\b)?"
    r"|\bf(?:am)?hx\b(?: of\b)?|\bfh of\b",
    re.I,
)
_BRACKETED = re.compile(r"\(\w*\)|\[[^]]*\]")
_RULED_OUT = re.compile(r"\b(?:no|not|denies|without|negative)\b", re.I)


def _categories_between(first: str, last: str, ordered: list[str]) -> list[str]:
    """Categories from first to last in tabular order, where C7A comes before C76.

    A range can name an end that has no category any more (I60-I64, when I64 is gone), so
    the ends are the nearest categories inside it.
    """
    plain = [i for i, c in enumerate(ordered) if first <= c <= last and c[2].isdigit()]
    ends = [ordered.index(c) for c in (first, last) if c in ordered]
    positions = [*plain, *ends]
    return ordered[min(positions) : max(positions) + 1] if positions else []


def _covered_categories(
    tabular_xml: Path, ordered: list[str]
) -> dict[str, tuple[str, ...]]:
    """The categories each family-history code's "Conditions classifiable to" names."""
    covered: dict[str, tuple[str, ...]] = {}
    for note, code in read_tabular_inclusion_terms(tabular_xml).iter_rows():
        found = _CLASSIFIABLE.fullmatch(note.strip())
        if found is not None and code.startswith(FAMILY_HISTORY_CATEGORIES):
            covered[code] = tuple(
                category
                for first, last in _RANGE.findall(found.group(1))
                for category in _categories_between(first, last or first, ordered)
            )
    return covered


def _words(text: str) -> set[str]:
    """term_key's words, without bracketed abbreviations and "unspecified"."""
    return set(term_key(_BRACKETED.sub(" ", text)).split()) - {"unspecified"}


def _pick(
    family_code: str,
    described: dict[str, set[str]],
    condition: set[str],
    category: set[str],
) -> str | None:
    """The billable code under a family-history code that fits a condition's words.

    That is the code whose own words (the ones its neighbours don't all share) are all in
    the condition's description, such as Z80.41 for one that says "ovary", or failing that
    in its description and category title together. Otherwise it is the "other" code, which
    ends in 9, or in 8 where there is no 9.
    """
    if family_code in described:
        return family_code
    under = {c: w for c, w in described.items() if c.startswith(family_code)}
    shared = set.intersection(*under.values()) if under else set()
    for known in (condition, condition | category):
        fitting = {
            code: len(words - shared)
            for code, words in under.items()
            if all(any(k.endswith(w) for k in known) for w in words - shared)
        }
        if fitting:
            return max(fitting, key=lambda c: (fitting[c], c))
    return next((c for end in "98" if (c := family_code + end) in under), None)


def build_family_history(
    tabular_xml: Path, codes: pl.DataFrame, categories: pl.DataFrame
) -> pl.DataFrame:
    """Columns ICD10-CM-CODE and family_history_code: what codes each condition's history.

    One row for each billable code in a range that a "Conditions classifiable to ..." note
    names under Z80 to Z84; when two notes cover it, the narrower one wins (F10 is in
    Z81.1's own range, not only in Z81.8's "elsewhere in F01-F99").
    categories is read_tabular_xml's table, in the tabular list's order.
    """
    titles = dict(categories.select(CODE_COLUMN, "description").iter_rows())
    descriptions = dict(codes.select(CODE_COLUMN, "description").iter_rows())
    described = {
        code: _words(text)
        for code, text in descriptions.items()
        if code.startswith(FAMILY_HISTORY_CATEGORIES)
    }
    family_code_for: dict[str, str] = {}
    covered = _covered_categories(tabular_xml, list(titles))
    for family_code in sorted(covered, key=lambda c: -len(covered[c])):
        family_code_for |= dict.fromkeys(covered[family_code], family_code)
    rows = []
    for code, description in descriptions.items():
        category = code[:3]
        if category not in family_code_for:
            continue
        picked = _pick(
            family_code_for[category],
            described,
            _words(description),
            _words(titles[category]),
        )
        if picked is not None:
            rows.append((code, picked))
    return pl.DataFrame(
        rows,
        schema={CODE_COLUMN: pl.String, "family_history_code": pl.String},
        orient="row",
    )


def split_family_history(query: str) -> str | None:
    """The condition in a family-history query, or None when it isn't one.

    "family history of gout" and "gout, family history" both give "gout". A query that
    rules it out ("no family history of gout") gives None, and so does one that names no
    condition.
    """
    found = _FAMILY_HISTORY.search(query)
    if found is None or _RULED_OUT.search(query):
        return None
    condition = f"{query[: found.start()]} {query[found.end() :]}".strip(" ,;:-")
    return " ".join(condition.split()) or None


MATCHED_PREFIX = "family history of "


class FamilyHistoryRetriever:
    """Wraps DefaultFirstRetriever: "family history of X" gets X's family-history code.

    matched_text says which code the condition has, such as "family history of I10". The
    other results keep the wrapped retriever's order.
    """

    def __init__(
        self, inner: DefaultFirstRetriever, kb: KnowledgeBase, table: pl.DataFrame
    ) -> None:
        self._inner = inner
        self._book = CodeBook(kb)
        self._family_code = dict(
            table.select(CODE_COLUMN, "family_history_code").iter_rows()
        )

    @property
    def name(self) -> str:
        return self._inner.name

    def correct_query(self, query: str) -> str:
        return self._inner.correct_query(query)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        condition = split_family_history(query)
        if condition is None:
            return self._inner.search(query, top_k)
        phrase = f"family history of {condition}"
        results = self._inner.search(phrase, top_k)
        if top_k <= 0 or self._inner.default_for(phrase) is not None:
            return results
        found = self._inner.search(condition, top_k=1)
        if not found or found[0].code.startswith(FAMILY_HISTORY_CATEGORIES):
            return results
        code = self._family_code.get(found[0].code, OTHER_CONDITIONS_CODE)
        return self._book.put_first(
            results, code, f"{MATCHED_PREFIX}{found[0].code}", top_k
        )

    def search_with_siblings(
        self, query: str, top_k: int = 5
    ) -> list[SearchResultWithSiblings]:
        return self._book.with_siblings(self.search(query, top_k))

    def is_good_match(self, query: str, top: Match) -> bool:
        """A family-history code is only as good as the match for the condition itself."""
        condition = split_family_history(query)
        if condition is None or not top.matched_text.startswith(MATCHED_PREFIX):
            return self._inner.is_good_match(query, top)
        found = self._inner.search(condition, top_k=1)
        return bool(found) and self._inner.is_good_match(condition, found[0])

    def save(self, directory: Path) -> None:
        self._inner.save(directory)
