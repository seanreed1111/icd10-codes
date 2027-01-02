"""Other names for each code, from the tabular list and the Alphabetic Index.

The code descriptions alone miss everyday wording: "high blood pressure" appears only as
an inclusion term under I10, and "Pain, abdominal" only in the Index. This module turns
those into a description_aliases list per billable code:

- tabular inclusion terms (the <includes> and <inclusionTerm> notes);
- Index terms that name a code, as "Main term, subterm";
- Index terms that only say "see" or "see also" another term take that term's codes.

A term on a category or partial code (I25.1, H35.0-) goes to every billable code under it.
Index terms held out for the lookup benchmark are left out, so they can't leak into the
search index.
"""

import bisect
import json
from pathlib import Path

import polars as pl

from icd10_codes.cdc_files import (
    CODE_COLUMN,
    read_index_entries,
    read_tabular_inclusion_terms,
)
from icd10_codes.lay_terms import rewrite_lay_terms

HELD_OUT_FILE = "index-terms-heldout.jsonl"


def load_held_out_terms(path: Path) -> set[str]:
    """Lower-cased phrases from the benchmark's held-out Index terms (empty if no file)."""
    if not path.is_file():
        return set()
    return {
        json.loads(line)["phrase"].lower()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _expander(billable: list[str]):
    ordered = sorted(billable)
    exact = set(ordered)

    def expand(code: str) -> list[str]:
        if code in exact:
            return [code]
        start = bisect.bisect_left(ordered, code)
        end = start
        while end < len(ordered) and ordered[end].startswith(code):
            end += 1
        return ordered[start:end]

    return expand


def resolve_see_references(entries: pl.DataFrame) -> pl.DataFrame:
    """Give each "see" or "see also" term with no code the codes of the term it names.

    Matching is on the full term text, ignoring case ("see Pain, abdominal" takes the
    codes of the term "Pain, abdominal"). Generic targets such as "condition" match
    nothing and are dropped.
    """
    coded = entries.filter(pl.col(CODE_COLUMN).is_not_null())
    by_text = coded.select(
        pl.col("term").str.to_lowercase().alias("target"), CODE_COLUMN
    )
    refs = entries.filter(pl.col(CODE_COLUMN).is_null())
    resolved = refs.select(
        "term", pl.coalesce("see", "see_also").str.to_lowercase().alias("target")
    ).join(by_text, on="target", how="inner")
    return pl.concat(
        [coded.select("term", CODE_COLUMN), resolved.select("term", CODE_COLUMN)]
    )


def build_aliases(
    tabular_xml: Path,
    index_xml: Path,
    codes: pl.DataFrame,
    held_out: frozenset[str] | set[str] = frozenset(),
) -> pl.DataFrame:
    """Return ICD10-CM-CODE and description_aliases (list of str) for every code in codes.

    Aliases keep their first-seen order (tabular terms, then Index terms), drop repeats
    and the code's own description (ignoring case), and leave out held-out terms.
    """
    expand = _expander(codes[CODE_COLUMN].to_list())
    terms = pl.concat(
        [
            read_tabular_inclusion_terms(tabular_xml),
            resolve_see_references(read_index_entries(index_xml)),
        ]
    )
    descriptions = dict(zip(codes[CODE_COLUMN], codes["description"], strict=True))
    aliases: dict[str, list[str]] = {}
    seen: set[tuple[str, str]] = set()
    for term, code in terms.iter_rows():
        if term.lower() in held_out:
            continue
        # Search rewrites everyday words in the query, so an alias that holds one is also
        # kept in the rewritten form: "Cancer, breast" and "malignant neoplasm, breast".
        for alias in dict.fromkeys((term, rewrite_lay_terms(term))):
            lowered = alias.lower()
            if lowered in held_out:
                continue
            for billable in expand(code):
                key = (billable, lowered)
                if key in seen or lowered == descriptions[billable].lower():
                    continue
                seen.add(key)
                aliases.setdefault(billable, []).append(alias)
    return pl.DataFrame(
        {
            CODE_COLUMN: codes[CODE_COLUMN],
            "description_aliases": [aliases.get(c, []) for c in codes[CODE_COLUMN]],
        },
        schema={CODE_COLUMN: pl.String, "description_aliases": pl.List(pl.String)},
    )
