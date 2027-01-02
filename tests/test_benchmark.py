"""The lookup benchmark: case files, Index term sampling, scoring and the report."""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from icd10_codes.benchmark import (
    LookupCase,
    app,
    evaluate,
    load_cases,
    load_test_v1,
    make_typo,
    render_report,
    sample_index_cases,
    summarize,
    typo_cases,
    write_cases,
)
from icd10_codes.cdc_files import CODE_COLUMN, read_index_terms
from icd10_codes.retriever import Match

INDEX_XML = """<?xml version="1.0" encoding="utf-8"?>
<ICD10CM.index>
  <letter>
    <title>A</title>
    <mainTerm>
      <title>Abscess<nemod>(connective tissue)</nemod></title>
      <code>L02.91</code>
      <term level="1">
        <title>brain<nemod>(any part)</nemod></title>
        <code>G06.0</code>
      </term>
      <term level="1">
        <title>abdomen</title>
        <see>Abscess, peritoneum</see>
        <term level="2">
          <title>wall</title>
          <code>L02.211</code>
        </term>
      </term>
    </mainTerm>
    <mainTerm>
      <title>Achalasia</title>
      <code>K22.0</code>
    </mainTerm>
    <mainTerm>
      <title>Ache</title>
      <see>Pain</see>
    </mainTerm>
    <mainTerm>
      <title>Albinism</title>
      <code>E70.30</code>
    </mainTerm>
  </letter>
</ICD10CM.index>
"""


@dataclass
class FakeHit:
    code: str
    description: str

    @property
    def matched_text(self) -> str:
        return self.description


class FakeSearcher:
    def __init__(self, answers: dict[str, list[str]]) -> None:
        self._answers = answers

    def search(self, query: str, top_k: int = 5) -> list[FakeHit]:
        return [FakeHit(c, f"desc {c}") for c in self._answers.get(query, [])][:top_k]

    def is_good_match(self, query: str, top: Match) -> bool:
        return not query.startswith("missing")


def test_read_index_terms(tmp_path: Path) -> None:
    path = tmp_path / "index.xml"
    path.write_text(INDEX_XML)
    terms = read_index_terms(path)
    assert terms.rows() == [
        ("Abscess", "L0291"),
        ("Abscess, brain", "G060"),
        ("Abscess, abdomen, wall", "L02211"),
        ("Achalasia", "K220"),
        ("Albinism", "E7030"),
    ]


def test_sample_index_cases_skips_non_billable_and_own_description() -> None:
    terms = pl.DataFrame(
        {
            "term": [
                "Abscess",
                "Abscess, brain",
                "Achalasia",
                "Albinism",
                "Abscess, brain",
            ],
            CODE_COLUMN: ["L0291", "G060", "K220", "E703", "G061"],
        }
    )
    billable = pl.DataFrame(
        {
            CODE_COLUMN: ["L0291", "G060", "G061", "K220"],
            "description": [
                "Cutaneous abscess, unspecified",
                "Intracranial abscess",
                "x",
                "Achalasia",
            ],
        }
    )
    cases = sample_index_cases(terms, billable, n=2, seed=1)
    # Achalasia is its code's own description and E703 isn't billable, so two are left.
    assert cases == [
        LookupCase("Abscess", ("L0291",), "index"),
        LookupCase("Abscess, brain", ("G060", "G061"), "index"),
    ]
    with pytest.raises(ValueError, match="only 2 usable"):
        sample_index_cases(terms, billable, n=3)


def test_sample_index_cases_is_repeatable() -> None:
    terms = pl.DataFrame(
        {"term": [f"term {i}" for i in range(50)], CODE_COLUMN: ["A000"] * 50}
    )
    billable = pl.DataFrame({CODE_COLUMN: ["A000"], "description": ["Cholera"]})
    assert sample_index_cases(terms, billable, n=10, seed=7) == sample_index_cases(
        terms, billable, n=10, seed=7
    )


def test_write_and_load_cases_round_trip(tmp_path: Path) -> None:
    cases = [LookupCase("high blood pressure", ("I10",), "lay")]
    path = tmp_path / "cases.jsonl"
    write_cases(cases, path)
    assert load_cases(path, "lay") == cases


def test_load_cases_rejects_a_case_without_codes(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({"phrase": "cough", "codes": []}) + "\n")
    with pytest.raises(ValueError, match="needs a phrase and at least one code"):
        load_cases(path, "lay")


def test_load_test_v1_reads_the_integration_cases() -> None:
    cases = load_test_v1()
    assert len(cases) == 20
    assert all(c.source == "test_v1" and len(c.codes) == 1 for c in cases)


def test_evaluate_and_summarize() -> None:
    cases = [
        LookupCase("first", ("A",), "lay"),
        LookupCase("second", ("B", "C"), "lay"),  # C at rank 2 counts
        LookupCase("missing", ("D",), "index"),
    ]
    searcher = FakeSearcher(
        {"first": ["A", "X"], "second": ["X", "C", "B"], "missing": ["X"]}
    )
    descriptions = {"A": "Something, unspecified", "B": "b", "C": "c", "D": "d"}
    results = evaluate(searcher, cases, descriptions, top_k=10)
    assert [r.rank for r in results] == [1, 2, None]
    assert [r.expects_unspecified for r in results] == [True, False, False]
    assert [r.answered for r in results] == [True, True, False]
    metrics = summarize(results)
    assert metrics.cases == 3
    assert metrics.hit_at_1 == pytest.approx(1 / 3)
    assert metrics.hit_at_5 == pytest.approx(2 / 3)
    assert metrics.mrr == pytest.approx((1 + 0.5) / 3)
    assert summarize([]).cases == 0


def test_render_report_lists_sources_and_misses() -> None:
    cases = [LookupCase("first", ("A",), "lay"), LookupCase("missing", ("D",), "index")]
    results = evaluate(FakeSearcher({"first": ["A"]}), cases, {}, top_k=10)
    report = render_report(
        results,
        release_label="FY2027 (October 1, 2026)",
        kb_size=2,
        retriever_name="fake",
        top_k=10,
        run_at=datetime(2026, 12, 30, 9, 0),
    )
    assert "| All | 2 | 0.500 | 0.500 | 0.500 |" in report
    assert "| lay | 1 | 1.000 | 1.000 | 1.000 |" in report
    assert "| missing | D | >10 | (nothing) |" in report


def test_report_counts_first_results_replaced_by_no_good_match() -> None:
    cases = [
        LookupCase("right", ("A",), "lay"),
        LookupCase("missing but right", ("A",), "lay"),
        LookupCase("wrong", ("A",), "lay"),
        LookupCase("missing", ("A",), "lay"),
        LookupCase("nothing", ("A",), "lay"),
    ]
    hits = {"right": ["A"], "missing but right": ["A"], "wrong": ["X"]}
    searcher = FakeSearcher({**hits, "missing": ["X"]})
    report = render_report(
        evaluate(searcher, cases, {}),
        release_label="FY2027",
        kb_size=1,
        retriever_name="fake",
        top_k=10,
        run_at=datetime(2026, 12, 30, 9, 0),
    )
    assert "| lay | 1 | 1 | 1 | 1 |" in report


def test_cli_run_writes_a_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ICD10_RESULTS_DIR", str(tmp_path))
    result = CliRunner().invoke(app, ["run", "--top-k", "5"])
    assert result.exit_code == 0, result.output
    reports = list(tmp_path.glob("lookup_benchmark_*.md"))
    assert len(reports) == 1
    assert "## By source" in reports[0].read_text()


def test_make_typo_swaps_two_letters_in_the_longest_word() -> None:
    assert make_typo("essential hypertension") == "essential hyperetnsion"
    assert make_typo("high blood pressure") is None  # swapping "ss" changes nothing
    assert make_typo("flu shot") is None  # no word of 6+ letters


def test_typo_cases_keep_the_codes() -> None:
    cases = typo_cases(
        [
            LookupCase("migraine", ("G43909",), "lay"),
            LookupCase("gout", ("M109",), "lay"),
        ]
    )
    assert cases == [LookupCase("migarine", ("G43909",), "typo")]
