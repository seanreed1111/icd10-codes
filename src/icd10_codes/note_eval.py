"""Note-coding evaluation: predict every diagnosis code for a clinical note (CodiEsp).

This is the research path. Each English CodiEsp note is split into overlapping windows of
sentences (plus the whole note), every window is searched, and a code is predicted when it
comes up often and strongly enough. Predictions are scored against the note's gold
diagnosis codes with micro and macro precision, recall and F1.

The settings (window size, results per window, score threshold, votes, how scores are
combined) are tuned on the CodiEsp train split (500 notes) and reported on the dev split
(250 notes). The test split is never read.

Gold codes are split by whether they are billable in the release in use:

- billable codes, including 3-character ones such as I10, are the main score;
- the rest (about 8% of dev: category headers such as R51, codes the CDC has since split
  such as M54.5, and 7th-character codes written without their last character such as
  W19.XXX) are scored in a second, "prefix" view, where a predicted code under the gold
  code counts as a hit (R51.9 for R51).

Run it with `uv run icd10-note-eval run`; it writes a markdown report to results/. The
CodiEsp gold set is kept in the repository as one zip (codiesp-gold.zip); `run` unpacks it
into a git-ignored folder the first time, and `icd10-note-eval unpack` does only that.
"""

import itertools
import re
import time
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal, Protocol

import polars as pl
import typer

from icd10_codes.index_cache import load_retriever
from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.settings import Settings

Aggregation = Literal["max", "sum"]
Split = Literal["train", "dev"]

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
MIN_SENTENCE_WORDS = 3
MAX_TOP_K = 20

# The grid the train split is searched over. Thresholds are on the retriever's own score:
# BM25 scores have no upper bound, TF-IDF cosine scores run from 0 to 1.
WINDOWS = (1, 2, 3)
TOP_KS = (1, 3, 5, 10)
MIN_VOTES = (1, 2)
AGGREGATIONS: tuple[Aggregation, ...] = ("max", "sum")
THRESHOLDS = {
    "bm25": (0.0, 5.0, 7.5, 10.0, 12.5, 15.0, 20.0),
    "tfidf": (0.0, 0.1, 0.2, 0.3, 0.4, 0.5),
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def normalize_code(code: str) -> str:
    """CodiEsp writes codes in lower case with a dot ("n39.0"); the release has "N390"."""
    return re.sub(r"[^0-9A-Z]", "", code.upper())


def load_gold(tsv: Path) -> dict[str, set[str]]:
    """Read a CodiEsp *D.tsv (note id, code) into {note id: set of codes}."""
    gold: dict[str, set[str]] = defaultdict(set)
    for line in tsv.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        note_id, code = line.split("\t")[:2]
        gold[note_id].add(normalize_code(code))
    return dict(gold)


def load_split(
    codiesp_dir: Path, split: Split
) -> tuple[list[str], dict[str, set[str]]]:
    """Note ids (sorted) and gold codes for a split with English text and gold codes."""
    split_dir = codiesp_dir / split
    gold = load_gold(split_dir / f"{split}D.tsv")
    text_dir = split_dir / "text_files_en"
    note_ids = sorted(i for i in gold if (text_dir / f"{i}.txt").is_file())
    return note_ids, {i: gold[i] for i in note_ids}


def unpack_codiesp(zip_path: Path, codiesp_dir: Path) -> bool:
    """Unpack the CodiEsp gold zip so that codiesp_dir exists. False if it already did.

    The zip holds one top folder (final_dataset_v4_to_publish/), which is unpacked next to
    itself: codiesp_dir's parent. Members that would land outside that parent are refused.
    """
    if codiesp_dir.is_dir():
        return False
    if not zip_path.is_file():
        raise FileNotFoundError(f"CodiEsp zip not found: {zip_path}")
    target = codiesp_dir.parent.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if not (target / name).resolve().is_relative_to(target):
                raise ValueError(f"unsafe path in {zip_path.name}: {name}")
        archive.extractall(target)
    if not codiesp_dir.is_dir():
        raise FileNotFoundError(f"{zip_path.name} did not contain {codiesp_dir.name}/")
    return True


def read_note(codiesp_dir: Path, split: Split, note_id: str) -> str:
    path = codiesp_dir / split / "text_files_en" / f"{note_id}.txt"
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_note(text: str, window: int, stride: int | None = None) -> list[str]:
    """Overlapping windows of `window` sentences, moving by `stride`, plus the whole note.

    Sentences under three words are dropped. stride defaults to half the window (at least
    1), so each sentence appears in about two windows.
    """
    text = re.sub(r"\s+", " ", text).strip()
    sentences = [
        s for s in SENTENCE_END.split(text) if len(s.split()) >= MIN_SENTENCE_WORDS
    ]
    step = stride or max(1, window // 2)
    chunks = [
        " ".join(sentences[i : i + window])
        for i in range(0, max(1, len(sentences) - window + 1), step)
    ]
    return [c for c in chunks if c] + [text]


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


class ScoredHit(Protocol):
    @property
    def code(self) -> str: ...

    @property
    def score(self) -> float: ...


class Searcher(Protocol):
    """Anything that ranks codes for a text with scores; every Retriever qualifies."""

    def search(self, query: str, top_k: int = ...) -> Sequence[ScoredHit]: ...


# One note's search results: for each chunk, (code, score) in rank order.
NoteHits = list[list[tuple[str, float]]]


def search_notes(
    retriever: Searcher,
    notes: Sequence[str],
    window: int,
    top_k: int = MAX_TOP_K,
    cache: dict[str, list[tuple[str, float]]] | None = None,
) -> list[NoteHits]:
    """Search every chunk of every note, keeping the top `top_k` results per chunk.

    Pass the same cache to several calls to search a repeated chunk (the whole note comes
    back for every window size) only once.
    """
    cache = {} if cache is None else cache

    def hits(chunk: str) -> list[tuple[str, float]]:
        if chunk not in cache:
            cache[chunk] = [
                (r.code, r.score) for r in retriever.search(chunk, top_k=top_k)
            ]
        return cache[chunk]

    return [[hits(chunk) for chunk in chunk_note(note, window)] for note in notes]


@dataclass(frozen=True)
class PredictConfig:
    window: int
    top_k: int
    threshold: float
    min_votes: int
    aggregation: Aggregation

    def label(self) -> str:
        return (
            f"window={self.window} top_k={self.top_k} threshold={self.threshold:g} "
            f"votes={self.min_votes} {self.aggregation}"
        )


def predict(hits: NoteHits, cfg: PredictConfig) -> set[str]:
    """Codes found in at least min_votes chunks (within each chunk's top_k) whose
    combined score (max or sum over those chunks) is at least the threshold."""
    scores: dict[str, list[float]] = defaultdict(list)
    for chunk_hits in hits:
        for code, score in chunk_hits[: cfg.top_k]:
            scores[code].append(score)
    combine = max if cfg.aggregation == "max" else sum
    return {
        code
        for code, found in scores.items()
        if len(found) >= cfg.min_votes and combine(found) >= cfg.threshold
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scores:
    micro_precision: float
    micro_recall: float
    micro_f1: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    predicted_per_note: float


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _counts(
    predicted: set[str], gold: set[str], billable: frozenset[str], prefix: bool
) -> tuple[int, int, int]:
    """(true positives, predicted, gold) for one note.

    Without prefix, gold codes that aren't billable are left out. With prefix they count,
    and a gold code that isn't billable is found when a predicted code starts with it;
    each predicted code is used for at most one gold code.
    """
    exact = gold & billable
    tp = len(predicted & exact)
    if not prefix:
        return tp, len(predicted), len(exact)
    unused = sorted(predicted - exact)
    for code in sorted(gold - billable):
        match = next((p for p in unused if p.startswith(code)), None)
        if match is not None:
            tp += 1
            unused.remove(match)
    return tp, len(predicted), len(gold)


def score(
    predictions: Sequence[set[str]],
    golds: Sequence[set[str]],
    billable: frozenset[str],
    *,
    prefix: bool = False,
) -> Scores:
    """Micro scores (from counts summed over notes) and macro scores (mean per note).

    A note with no gold codes in view is left out of the macro averages.
    """
    tp_sum = pred_sum = gold_sum = 0
    per_note: list[tuple[float, float, float]] = []
    for predicted, gold in zip(predictions, golds, strict=True):
        tp, n_pred, n_gold = _counts(predicted, gold, billable, prefix)
        tp_sum, pred_sum, gold_sum = tp_sum + tp, pred_sum + n_pred, gold_sum + n_gold
        if n_gold:
            p = tp / n_pred if n_pred else 0.0
            r = tp / n_gold
            per_note.append((p, r, _f1(p, r)))
    micro_p = tp_sum / pred_sum if pred_sum else 0.0
    micro_r = tp_sum / gold_sum if gold_sum else 0.0
    n = len(per_note) or 1
    return Scores(
        micro_precision=micro_p,
        micro_recall=micro_r,
        micro_f1=_f1(micro_p, micro_r),
        macro_precision=sum(p for p, _, _ in per_note) / n,
        macro_recall=sum(r for _, r, _ in per_note) / n,
        macro_f1=sum(f for _, _, f in per_note) / n,
        predicted_per_note=pred_sum / max(1, len(predictions)),
    )


@dataclass(frozen=True)
class GoldBreakdown:
    """How a split's gold codes (one per note and code) sit in the release."""

    billable: int
    billable_three_character: int
    category_headers: int
    not_billable_other: int

    @property
    def total(self) -> int:
        return self.billable + self.category_headers + self.not_billable_other


def gold_breakdown(
    golds: Iterable[set[str]], billable: frozenset[str], categories: frozenset[str]
) -> GoldBreakdown:
    counts = defaultdict(int)
    for gold in golds:
        for code in gold:
            if code in billable:
                counts["billable"] += 1
                counts["three"] += len(code) == 3
            elif code in categories:
                counts["category"] += 1
            else:
                counts["other"] += 1
    return GoldBreakdown(
        counts["billable"], counts["three"], counts["category"], counts["other"]
    )


# ---------------------------------------------------------------------------
# Tuning and report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TunedRow:
    cfg: PredictConfig
    scores: Scores


def grid(retriever_name: str) -> list[PredictConfig]:
    return [
        PredictConfig(w, k, t, v, a)
        for w, k, t, v, a in itertools.product(
            WINDOWS, TOP_KS, THRESHOLDS[retriever_name], MIN_VOTES, AGGREGATIONS
        )
    ]


def tune(
    hits_by_window: dict[int, list[NoteHits]],
    golds: Sequence[set[str]],
    billable: frozenset[str],
    configs: Iterable[PredictConfig],
) -> list[TunedRow]:
    """Score every config on the searched notes, best micro F1 first."""
    rows = [
        TunedRow(
            cfg,
            score(
                [predict(h, cfg) for h in hits_by_window[cfg.window]], golds, billable
            ),
        )
        for cfg in configs
    ]
    return sorted(rows, key=lambda r: r.scores.micro_f1, reverse=True)


def _scores_row(label: str, s: Scores) -> str:
    return (
        f"| {label} | {s.micro_precision:.3f} | {s.micro_recall:.3f} | "
        f"**{s.micro_f1:.3f}** | {s.macro_precision:.3f} | {s.macro_recall:.3f} | "
        f"{s.macro_f1:.3f} | {s.predicted_per_note:.1f} |"
    )


SCORES_HEADER = [
    "| | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 | Codes per note |",
    "|---|---|---|---|---|---|---|---|",
]


def render_report(
    *,
    retriever_name: str,
    release: str,
    n_train: int,
    n_dev: int,
    tuned: Sequence[TunedRow],
    dev_exact: Scores,
    dev_prefix: Scores,
    dev_gold: GoldBreakdown,
    seconds: float,
) -> str:
    best = tuned[0]
    g = dev_gold
    lines = [
        "# Note-coding evaluation (CodiEsp diagnoses)",
        "",
        f"- Run: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Release: ICD-10-CM {release}; retriever: {retriever_name}",
        f"- Tuned on train ({n_train} notes, {len(tuned)} settings); "
        f"reported on dev ({n_dev} notes); test not read",
        f"- Best settings on train: {best.cfg.label()}",
        f"- Took {seconds:.0f} s",
        "",
        "## Dev",
        "",
        *SCORES_HEADER,
        _scores_row("Billable gold codes", dev_exact),
        _scores_row("All gold codes, prefix match", dev_prefix),
        "",
        f"Dev gold codes: {g.total} (one per note and code). {g.billable} are billable "
        f"in {release}, {g.billable_three_character} of them 3-character codes such as "
        f"I10. {g.category_headers} are category headers (R51, N63) and "
        f"{g.not_billable_other} are other codes that aren't billable in {release}, "
        "mostly codes the CDC has split since 2018 (M54.5) or 7th-character codes "
        "without their last character (W19.XXX). The second row counts those too, "
        "found when a predicted code starts with them.",
        "",
        "## Train: best 10 settings",
        "",
        "| Window | top_k | Threshold | Votes | Combine | Micro F1 | Macro F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in tuned[:10]:
        c, s = row.cfg, row.scores
        lines.append(
            f"| {c.window} | {c.top_k} | {c.threshold:g} | {c.min_votes} | "
            f"{c.aggregation} | {s.micro_f1:.3f} | {s.macro_f1:.3f} |"
        )
    return "\n".join(lines) + "\n"


app = typer.Typer(help="Note-coding evaluation on CodiEsp.", no_args_is_help=True)


@app.callback()
def _main() -> None:
    """Note-coding evaluation on CodiEsp."""


@app.command()
def unpack() -> None:
    """Unpack the CodiEsp gold zip (run does this itself the first time)."""
    settings = Settings()
    if unpack_codiesp(settings.codiesp_zip, settings.codiesp_dir):
        typer.echo(f"Unpacked {settings.codiesp_zip.name} to {settings.codiesp_dir}")
    else:
        typer.echo(f"Already unpacked: {settings.codiesp_dir}")


@app.command()
def run(
    output: Annotated[
        Path | None, typer.Option(help="Report path (default results/...).")
    ] = None,
) -> None:
    """Tune on CodiEsp train, score on dev, and write a markdown report."""
    settings = Settings()
    started = time.perf_counter()
    retriever = load_retriever(settings)
    kb = KnowledgeBase(settings.codes_path)
    billable = frozenset(e.code for e in kb.entries)
    categories = frozenset(
        pl.read_csv(settings.processed_dir / "categories.csv", infer_schema=False)[
            "ICD10-CM-CODE"
        ]
    )
    codiesp = settings.codiesp_dir
    if unpack_codiesp(settings.codiesp_zip, codiesp):
        typer.echo(f"Unpacked {settings.codiesp_zip.name} to {codiesp}")
    train_ids, train_gold = load_split(codiesp, "train")
    dev_ids, dev_gold = load_split(codiesp, "dev")
    train_notes = [read_note(codiesp, "train", i) for i in train_ids]
    dev_notes = [read_note(codiesp, "dev", i) for i in dev_ids]
    typer.echo(f"Searching {len(train_notes)} train notes…")
    cache: dict[str, list[tuple[str, float]]] = {}
    train_hits = {
        w: search_notes(retriever, train_notes, w, cache=cache) for w in WINDOWS
    }
    tuned = tune(
        train_hits,
        [train_gold[i] for i in train_ids],
        billable,
        grid(retriever.name),
    )
    best = tuned[0].cfg
    typer.echo(f"Best on train: {best.label()}; searching {len(dev_notes)} dev notes…")
    dev_hits = search_notes(retriever, dev_notes, best.window)
    dev_predictions = [predict(h, best) for h in dev_hits]
    dev_golds = [dev_gold[i] for i in dev_ids]
    exact = score(dev_predictions, dev_golds, billable)
    prefix = score(dev_predictions, dev_golds, billable, prefix=True)
    report = render_report(
        retriever_name=retriever.name,
        release=settings.release,
        n_train=len(train_ids),
        n_dev=len(dev_ids),
        tuned=tuned,
        dev_exact=exact,
        dev_prefix=prefix,
        dev_gold=gold_breakdown(dev_golds, billable, categories),
        seconds=time.perf_counter() - started,
    )
    path = (
        output or settings.results_dir / f"note_eval_{datetime.now():%Y%m%d_%H%M%S}.md"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    typer.echo(
        f"Dev micro F1 {exact.micro_f1:.3f} (P {exact.micro_precision:.3f}, "
        f"R {exact.micro_recall:.3f}); macro F1 {exact.macro_f1:.3f}"
    )
    typer.echo(f"Report: {path}")
