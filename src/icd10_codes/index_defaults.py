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
- "see" references are followed, up to three steps, by lookup form;
- a code that isn't billable is replaced by its one billable "unspecified" child when
  there is exactly one (H10.02- becomes H10.029); otherwise the term is skipped;
- a key that leads to more than one code is ambiguous and dropped;
- a term's nonessential modifiers (the parenthesized words the Index marks as optional)
  give extra keys, so "urinary tract infection" matches "Infection, urinary (tract)".
  Those keys only fill gaps and never override a key made from a term's own words.

Index terms held out for the lookup benchmark are left out, along with any key that
equals a held-out term's key, so they can't leak into the ranking.
"""

import bisect
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import polars as pl

from icd10_codes.cdc_files import CODE_COLUMN, read_index_entries
from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.retriever import Retriever, SearchResult, SearchResultWithSiblings

MAX_SEE_STEPS = 3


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


def _default_billable(
    code: str, billable: list[str], descriptions: dict[str, str]
) -> str | None:
    """The code itself if billable, else its one billable "unspecified" descendant."""
    if code in descriptions:
        return code
    start = bisect.bisect_left(billable, code)
    children = []
    for candidate in billable[start:]:
        if not candidate.startswith(code):
            break
        children.append(candidate)
    unspecified = [c for c in children if "unspecified" in descriptions[c].lower()]
    return unspecified[0] if len(unspecified) == 1 else None


def build_index_defaults(
    index_xml: Path,
    codes: pl.DataFrame,
    held_out: frozenset[str] | set[str] = frozenset(),
) -> pl.DataFrame:
    """Columns key, ICD10-CM-CODE and term: one default code per unambiguous key."""
    descriptions = dict(zip(codes[CODE_COLUMN], codes["description"], strict=True))
    billable = sorted(descriptions)
    entries = read_index_entries(index_xml)
    by_lookup: dict[str, str] = {}
    for lookup, code in (
        entries.filter(pl.col(CODE_COLUMN).is_not_null())
        .select(pl.col("lookup").str.to_lowercase(), CODE_COLUMN)
        .iter_rows()
    ):
        by_lookup.setdefault(lookup, code)
    for text, code in (
        entries.filter(pl.col(CODE_COLUMN).is_not_null())
        .select(pl.col("term").str.to_lowercase(), CODE_COLUMN)
        .iter_rows()
    ):
        by_lookup.setdefault(text, code)
    see_of = {
        text.lower(): see.lower()
        for text, see in entries.filter(pl.col("see").is_not_null())
        .select("term", "see")
        .iter_rows()
    }

    def resolve(target: str) -> str | None:
        for _ in range(MAX_SEE_STEPS):
            if target in by_lookup:
                return by_lookup[target]
            if target not in see_of:
                return None
            target = see_of[target]
        return None

    held_out_keys = {term_key(t) for t in held_out}
    codes_by_key: dict[str, set[str]] = defaultdict(set)
    term_by_key: dict[str, str] = {}
    # Keys from the term's own words come first. Keys that also hold one of its
    # nonessential modifiers ("Infection, urinary (tract)" gives "infection tract
    # urinary") only fill gaps: they never replace or block a key of the first kind.
    variant_codes: dict[str, set[str]] = defaultdict(set)
    variant_terms: dict[str, str] = {}
    for term, code, see, lookup, modifiers in entries.select(
        "term", CODE_COLUMN, "see", "lookup", "modifiers"
    ).iter_rows():
        if term.lower() in held_out:
            continue
        raw = code if code is not None else resolve(see.lower()) if see else None
        if raw is None:
            continue
        default = _default_billable(raw, billable, descriptions)
        if default is None:
            continue
        for text in {term, lookup}:
            key = term_key(text)
            if key and key not in held_out_keys:
                codes_by_key[key].add(default)
                term_by_key.setdefault(key, term)
            for modifier in modifiers:
                variant = term_key(f"{text} {modifier}")
                if variant and variant != key and variant not in held_out_keys:
                    variant_codes[variant].add(default)
                    variant_terms.setdefault(variant, f"{term} ({modifier})")
    for key, found in variant_codes.items():
        if key not in codes_by_key:
            codes_by_key[key] = found
            term_by_key[key] = variant_terms[key]
    rows = [
        (key, next(iter(found)), term_by_key[key])
        for key, found in sorted(codes_by_key.items())
        if len(found) == 1
    ]
    return pl.DataFrame(
        rows,
        schema={"key": pl.String, CODE_COLUMN: pl.String, "term": pl.String},
        orient="row",
    )


class DefaultFirstRetriever:
    """Wraps a retriever: when a query's words match an Index term, its code goes first.

    The rest of the results keep the wrapped retriever's order. The default result's
    matched_text is the Index term, with " (CDC Index default)" after it.
    """

    SUFFIX = " (CDC Index default)"

    def __init__(
        self, inner: Retriever, kb: KnowledgeBase, defaults: pl.DataFrame
    ) -> None:
        self._inner = inner
        self._descriptions = {e.code: e.description for e in kb.entries}
        self._siblings: dict[str, list[dict[str, str]]] = defaultdict(list)
        for e in kb.entries:
            self._siblings[e.code[:3]].append(
                {"code": e.code, "description": e.description}
            )
        self._defaults = {
            key: (code, term)
            for key, code, term in defaults.select(
                "key", CODE_COLUMN, "term"
            ).iter_rows()
            if code in self._descriptions
        }

    @property
    def name(self) -> str:
        return self._inner.name

    def correct_query(self, query: str) -> str:
        return self._inner.correct_query(query)

    def default_for(self, query: str) -> tuple[str, str] | None:
        """The (code, Index term) that the query's words match, if any."""
        return self._defaults.get(term_key(self.correct_query(query)))

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        results = self._inner.search(query, top_k)
        found = self.default_for(query)
        if found is None or top_k <= 0:
            return results
        code, term = found
        rest = [r for r in results if r.code != code]
        first = SearchResult(
            rank=1,
            code=code,
            description=self._descriptions[code],
            score=results[0].score if results else 0.0,
            matched_text=term + self.SUFFIX,
        )
        return [
            first,
            *(replace(r, rank=i) for i, r in enumerate(rest[: top_k - 1], start=2)),
        ]

    def search_with_siblings(
        self, query: str, top_k: int = 5
    ) -> list[SearchResultWithSiblings]:
        return [
            SearchResultWithSiblings(
                rank=r.rank,
                code=r.code,
                description=r.description,
                score=r.score,
                matched_text=r.matched_text,
                category_code=r.code[:3],
                siblings=self._siblings[r.code[:3]],
            )
            for r in self.search(query, top_k)
        ]

    def save(self, directory: Path) -> None:
        self._inner.save(directory)
