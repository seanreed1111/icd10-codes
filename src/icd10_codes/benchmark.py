"""Lookup benchmark: how often does a phrase find its code?

Each case is a phrase someone might type and the code (or codes) that answer it. The
benchmark searches every phrase, finds the rank of the first right code in the top k, and
reports hit@1, hit@5 and mean reciprocal rank (MRR, counting a miss as 0), overall and by
case source:

- test_v1: the 20 integration cases in tests/data/test_v1.json;
- lay: hand-written everyday phrases in benchmarks/lookup/lay-phrases.jsonl;
- typo: the lay phrases with two letters swapped in their longest word, made on the fly;
- index: Alphabetic Index terms sampled into benchmarks/lookup/index-terms-heldout.jsonl.
  The synonym build (synonyms.py) leaves these out of description_aliases, so they
  don't leak into the search index.

Run it with `uv run icd10-benchmark run`; it writes a markdown report to results/.
"""

import json
import random
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Protocol

import polars as pl
import typer

from icd10_codes.cdc_files import CODE_COLUMN, read_index_terms
from icd10_codes.index_cache import load_retriever
from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.retriever import Match
from icd10_codes.settings import PROJECT_ROOT, Settings
from icd10_codes.synonyms import HELD_OUT_FILE as INDEX_FILE

LAY_FILE = "lay-phrases.jsonl"
TEST_V1_PATH = PROJECT_ROOT / "tests" / "data" / "test_v1.json"
INDEX_SAMPLE_SIZE = 300
INDEX_SAMPLE_SEED = 2027
RETRIEVER_LABELS = {
    "bm25": "BM25 (bm25s, Lucene, k1=1.5, b=0.75; keeps with/without/not/no)",
    "tfidf": "TF-IDF (word 1-2 grams, English stop words), cosine",
}


@dataclass(frozen=True)
class LookupCase:
    phrase: str
    codes: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class CaseResult:
    case: LookupCase
    rank: (
        int | None
    )  # 1-based rank of the first right code in the top k, None if absent
    top_code: str | None
    top_description: str | None
    answered: bool  # the search calls its first result a good match
    expects_unspecified: bool  # a right code's description says "unspecified"


@dataclass(frozen=True)
class Metrics:
    cases: int
    hit_at_1: float
    hit_at_5: float
    mrr: float


class Hit(Match, Protocol):
    @property
    def code(self) -> str: ...


class Searcher(Protocol):
    """Anything that ranks codes for a phrase; every retriever.Retriever qualifies."""

    def search(self, query: str, top_k: int = ...) -> Sequence[Hit]: ...

    def is_good_match(self, query: str, top: Match) -> bool: ...


def load_cases(path: Path, source: str) -> list[LookupCase]:
    """Read a JSONL file of {"phrase": ..., "codes": [...]} lines."""
    cases: list[LookupCase] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        codes = tuple(row["codes"])
        if not row["phrase"] or not codes:
            raise ValueError(f"{path}:{line_no}: needs a phrase and at least one code")
        cases.append(LookupCase(phrase=row["phrase"], codes=codes, source=source))
    return cases


def load_test_v1(path: Path = TEST_V1_PATH) -> list[LookupCase]:
    """Read the integration cases ({"description", "expected_code"}) as lookup cases."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        LookupCase(
            phrase=row["description"], codes=(row["expected_code"],), source="test_v1"
        )
        for row in rows
    ]


def make_typo(phrase: str) -> str | None:
    """Swap two letters in the middle of the phrase's longest word of 6+ letters.

    "hypertension" becomes "hyperetnsion", the kind of slip a hurried typist makes. Returns
    None when the phrase has no word that long.
    """
    words = phrase.split()
    longest = max(words, key=len)
    if len(longest) < 6 or not longest.isalpha():
        return None
    mid = len(longest) // 2
    swapped = longest[: mid - 1] + longest[mid] + longest[mid - 1] + longest[mid + 1 :]
    if swapped == longest:
        return None
    return phrase.replace(longest, swapped, 1)


def typo_cases(cases: Sequence[LookupCase]) -> list[LookupCase]:
    """One misspelled copy of each case that has a long enough word, as source "typo"."""
    out: list[LookupCase] = []
    for case in cases:
        typo = make_typo(case.phrase)
        if typo is not None:
            out.append(LookupCase(typo, case.codes, "typo"))
    return out


def load_all_cases(benchmark_dir: Path) -> list[LookupCase]:
    lay = load_cases(benchmark_dir / LAY_FILE, "lay")
    return [
        *load_test_v1(),
        *lay,
        *typo_cases(lay),
        *load_cases(benchmark_dir / INDEX_FILE, "index"),
    ]


def sample_index_cases(
    index_terms: pl.DataFrame,
    billable: pl.DataFrame,
    n: int = INDEX_SAMPLE_SIZE,
    seed: int = INDEX_SAMPLE_SEED,
) -> list[LookupCase]:
    """Pick n Index terms that name a billable code, as cases.

    Terms whose text is the code's own description (ignoring case) are left out: the
    description is already in the search index, so they would test nothing new. Terms that
    appear with more than one code accept any of them.
    """
    descriptions = dict(
        zip(billable[CODE_COLUMN], billable["description"], strict=True)
    )
    by_term: dict[str, set[str]] = {}
    for term, code in index_terms.select("term", CODE_COLUMN).iter_rows():
        if code in descriptions and term.lower() != descriptions[code].lower():
            by_term.setdefault(term, set()).add(code)
    terms = sorted(by_term)
    if len(terms) < n:
        raise ValueError(f"only {len(terms)} usable Index terms, asked for {n}")
    picked = sorted(random.Random(seed).sample(terms, n))
    return [LookupCase(term, tuple(sorted(by_term[term])), "index") for term in picked]


def write_cases(cases: Iterable[LookupCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"phrase": c.phrase, "codes": list(c.codes)}) for c in cases]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(
    searcher: Searcher,
    cases: Sequence[LookupCase],
    descriptions: dict[str, str],
    top_k: int = 10,
) -> list[CaseResult]:
    results: list[CaseResult] = []
    for case in cases:
        hits = searcher.search(case.phrase, top_k=top_k)
        rank = next((i for i, h in enumerate(hits, 1) if h.code in case.codes), None)
        results.append(
            CaseResult(
                case=case,
                rank=rank,
                top_code=hits[0].code if hits else None,
                top_description=hits[0].description if hits else None,
                answered=bool(hits) and searcher.is_good_match(case.phrase, hits[0]),
                expects_unspecified=any(
                    "unspecified" in descriptions.get(code, "").lower()
                    for code in case.codes
                ),
            )
        )
    return results


def summarize(results: Sequence[CaseResult]) -> Metrics:
    n = len(results)
    if n == 0:
        return Metrics(0, 0.0, 0.0, 0.0)
    return Metrics(
        cases=n,
        hit_at_1=sum(r.rank == 1 for r in results) / n,
        hit_at_5=sum(r.rank is not None and r.rank <= 5 for r in results) / n,
        mrr=sum(1 / r.rank for r in results if r.rank is not None) / n,
    )


def _answer_row(label: str, results: Sequence[CaseResult]) -> str:
    """Right and wrong first results, shown or replaced by "no good match"."""
    found = [r for r in results if r.top_code is not None]
    counts = [
        sum((r.rank == 1) == right and r.answered == answered for r in found)
        for right, answered in (
            (True, True),
            (True, False),
            (False, True),
            (False, False),
        )
    ]
    return f"| {label} | " + " | ".join(map(str, counts)) + " |"


def _row(label: str, m: Metrics) -> str:
    return (
        f"| {label} | {m.cases} | {m.hit_at_1:.3f} | {m.hit_at_5:.3f} | {m.mrr:.3f} |"
    )


def render_report(
    results: Sequence[CaseResult],
    *,
    release_label: str,
    kb_size: int,
    retriever_name: str,
    top_k: int,
    run_at: datetime,
    index_load_seconds: float | None = None,
    search_ms_per_query: float | None = None,
    misses_per_source: int = 15,
) -> str:
    sources = sorted({r.case.source for r in results})
    header = "| Cases | n | hit@1 | hit@5 | MRR |\n|---|---|---|---|---|"
    lines = [
        "# ICD-10-CM Lookup Benchmark",
        "",
        f"**Run date:** {run_at:%Y-%m-%d %H:%M:%S}  ",
        f"**Code set:** {release_label}  ",
        f"**KB size:** {kb_size:,}  ",
        f"**Retriever:** {retriever_name}  ",
        f"**Searched top:** {top_k} (MRR counts a code outside the top {top_k} as 0)  ",
        *(
            [f"**Index load:** {index_load_seconds:.1f} s  "]
            if index_load_seconds is not None
            else []
        ),
        *(
            [f"**Search time:** {search_ms_per_query:.1f} ms per query"]
            if search_ms_per_query is not None
            else []
        ),
        "",
        "## By source",
        "",
        header,
        _row("All", summarize(results)),
        *(
            _row(s, summarize([r for r in results if r.case.source == s]))
            for s in sources
        ),
        "",
        "## No good match",
        "",
        'How many first results `icd10-search` shows, and how many it replaces with "no good match".',
        "",
        "| Cases | Right, shown | Right, hidden | Wrong, shown | Wrong, hidden |",
        "|---|---|---|---|---|",
        _answer_row("All", results),
        *(_answer_row(s, [r for r in results if r.case.source == s]) for s in sources),
        "",
        "## By the kind of code expected",
        "",
        'Lay phrases rarely give detail, so many expect a code whose description says "unspecified".',
        "",
        header,
        _row(
            'Expects an "unspecified" code',
            summarize([r for r in results if r.expects_unspecified]),
        ),
        _row(
            "Expects a specific code",
            summarize([r for r in results if not r.expects_unspecified]),
        ),
        "",
        "## Misses",
        "",
        f"Up to {misses_per_source} cases per source whose code was not ranked first.",
    ]
    for source in sources:
        misses = [r for r in results if r.case.source == source and r.rank != 1]
        lines += [
            "",
            f"### {source} ({len(misses)} not ranked first)",
            "",
            "| Phrase | Expected | Rank | Top result |",
            "|---|---|---|---|",
        ]
        for r in misses[:misses_per_source]:
            top = f"{r.top_code} {r.top_description}" if r.top_code else "(nothing)"
            rank = str(r.rank) if r.rank is not None else f">{top_k}"
            lines.append(
                f"| {r.case.phrase} | {', '.join(r.case.codes)} | {rank} | {top} |"
            )
    return "\n".join(lines) + "\n"


app = typer.Typer(help="Measure how well phrases find their ICD-10-CM codes.")


@app.command()
def run(
    top_k: Annotated[int, typer.Option("--top-k", "-k", min=1)] = 10,
    output_dir: Annotated[
        Path | None, typer.Option(help="Defaults to ICD10_RESULTS_DIR")
    ] = None,
) -> None:
    """Search every benchmark phrase and write a markdown report."""
    settings = Settings()
    kb = KnowledgeBase(settings.codes_path)
    descriptions = {e.code: e.description for e in kb.entries}
    started = time.perf_counter()
    retriever = load_retriever(settings)
    load_seconds = time.perf_counter() - started
    cases = load_all_cases(settings.benchmark_dir)
    started = time.perf_counter()
    results = evaluate(retriever, cases, descriptions, top_k=top_k)
    search_ms = (time.perf_counter() - started) * 1000 / max(len(cases), 1)
    run_at = datetime.now()
    report = render_report(
        results,
        release_label=settings.release_info.label,
        kb_size=len(kb.entries),
        retriever_name=RETRIEVER_LABELS[retriever.name],
        top_k=top_k,
        run_at=run_at,
        index_load_seconds=load_seconds,
        search_ms_per_query=search_ms,
    )
    out_dir = output_dir or settings.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"lookup_benchmark_{run_at:%Y%m%d_%H%M%S}.md"
    out_path.write_text(report, encoding="utf-8")
    for label, subset in [("All", results), *_by_source(results)]:
        m = summarize(subset)
        typer.echo(
            f"{label:8} n={m.cases:4}  hit@1={m.hit_at_1:.3f}  hit@5={m.hit_at_5:.3f}  "
            f"MRR={m.mrr:.3f}"
        )
    typer.echo(f"Index load {load_seconds:.1f} s, search {search_ms:.1f} ms per query")
    typer.echo(f"Report: {out_path}")


def _by_source(results: Sequence[CaseResult]) -> list[tuple[str, list[CaseResult]]]:
    sources = sorted({r.case.source for r in results})
    return [(s, [r for r in results if r.case.source == s]) for s in sources]


@app.command()
def sample_index_terms(
    n: Annotated[int, typer.Option(min=1)] = INDEX_SAMPLE_SIZE,
    seed: int = INDEX_SAMPLE_SEED,
) -> None:
    """Re-pick the held-out Index terms for the release in ICD10_RELEASE."""
    settings = Settings()
    terms = read_index_terms(settings.raw_dir / "index.xml")
    billable = pl.read_parquet(settings.codes_path).select(CODE_COLUMN, "description")
    cases = sample_index_cases(terms, billable, n=n, seed=seed)
    path = settings.benchmark_dir / INDEX_FILE
    write_cases(cases, path)
    typer.echo(f"Wrote {len(cases)} held-out Index terms to {path}")
