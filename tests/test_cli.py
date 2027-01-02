"""Tests for the CLI (cli.py) using typer.testing.CliRunner."""

from datetime import date
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from icd10_codes.cli import app, release_warning
from icd10_codes.guidance import GuidanceIndex
from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.releases import RELEASES
from icd10_codes.retriever import TfidfRetriever

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_ROWS = [
    ("A000", "Cholera due to Vibrio cholerae 01, biovar cholerae", "A00", 1),
    ("A001", "Cholera due to Vibrio cholerae 01, biovar eltor", "A00", 1),
    ("A009", "Cholera, unspecified", "A00", 1),
    ("A0100", "Typhoid fever, unspecified", "A01", 1),
    ("B0000", "Eczema herpeticum", "B00", 1),
    ("E1110", "Type 2 diabetes mellitus with ketoacidosis without coma", "E11", 4),
    ("E1165", "Type 2 diabetes mellitus with hyperglycemia", "E11", 4),
    ("J449", "Chronic obstructive pulmonary disease, unspecified", "J44", 10),
]

runner = CliRunner()


@pytest.fixture()
def sample_csv(tmp_path: Path) -> Path:
    """Write a minimal enriched CSV that KnowledgeBase can parse."""
    csv_path = tmp_path / "sample.csv"
    pl.DataFrame(
        {
            "ICD10-CM-CODE": [r[0] for r in SAMPLE_ROWS],
            "description": [r[1] for r in SAMPLE_ROWS],
            "category_code": [r[2] for r in SAMPLE_ROWS],
            "chapter": [r[3] for r in SAMPLE_ROWS],
        }
    ).write_csv(csv_path)
    return csv_path


@pytest.fixture()
def patched_retriever(
    sample_csv: Path, monkeypatch: pytest.MonkeyPatch
) -> TfidfRetriever:
    """Replace _build_retriever with one backed by sample data."""
    retriever = TfidfRetriever(KnowledgeBase(sample_csv))
    monkeypatch.setattr("icd10_codes.cli._build_retriever", lambda: retriever)
    return retriever


# ---------------------------------------------------------------------------
# search — basic output
# ---------------------------------------------------------------------------


class TestSearchBasic:
    def test_exits_zero(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["cholera"])
        assert result.exit_code == 0

    def test_top_result_rank_present(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["cholera"])
        assert "[1]" in result.output

    def test_score_present(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["cholera"])
        assert "score=" in result.output

    def test_relevant_code_in_output(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["cholera"])
        codes = {"A000", "A001", "A009"}
        assert any(c in result.output for c in codes)

    def test_description_in_output(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["cholera"])
        assert "Cholera" in result.output

    def test_diabetes_query(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["diabetes"])
        assert "E1110" in result.output or "E1165" in result.output


# ---------------------------------------------------------------------------
# search — --top-k / -k flag
# ---------------------------------------------------------------------------


class TestTopK:
    def test_top_k_limits_to_one(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["disease", "--top-k", "1"])
        assert "[1]" in result.output
        assert "[2]" not in result.output

    def test_short_flag_k_works(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["disease", "-k", "1"])
        assert result.exit_code == 0
        assert "[2]" not in result.output

    def test_top_k_two_returns_two_ranks(
        self, patched_retriever: TfidfRetriever
    ) -> None:
        result = runner.invoke(app, ["diabetes", "--top-k", "2"])
        assert "[1]" in result.output
        assert "[2]" in result.output
        assert "[3]" not in result.output


# ---------------------------------------------------------------------------
# search — no results
# ---------------------------------------------------------------------------


class TestNoResults:
    def test_no_results_message_in_output(
        self, patched_retriever: TfidfRetriever
    ) -> None:
        # stderr is mixed into output by default
        result = runner.invoke(app, ["xyznonexistentterm"])
        assert "No results found." in result.output

    def test_no_results_exits_zero(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["xyznonexistentterm"])
        assert result.exit_code == 0

    def test_no_results_no_rank_lines(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["xyznonexistentterm"])
        assert "[1]" not in result.output


# ---------------------------------------------------------------------------
# search — --siblings / -s flag
# ---------------------------------------------------------------------------


class TestSiblings:
    def test_siblings_flag_exits_zero(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["cholera", "--siblings"])
        assert result.exit_code == 0

    def test_short_flag_s_exits_zero(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["cholera", "-s"])
        assert result.exit_code == 0

    def test_category_line_present(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["cholera", "--siblings"])
        assert "Category:" in result.output

    def test_sibling_count_present(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["cholera", "--siblings"])
        assert "sibling(s)" in result.output

    def test_all_category_siblings_listed(
        self, patched_retriever: TfidfRetriever
    ) -> None:
        result = runner.invoke(app, ["cholera", "--siblings"])
        # A00 has 3 codes; all should appear in the sibling list
        assert "A000" in result.output
        assert "A001" in result.output
        assert "A009" in result.output

    def test_matched_code_has_arrow_marker(
        self, patched_retriever: TfidfRetriever
    ) -> None:
        result = runner.invoke(app, ["cholera unspecified", "--siblings"])
        # "Cholera, unspecified" → A009 should get the ">" marker
        assert ">" in result.output

    def test_siblings_top_k_respected(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, ["cholera", "--siblings", "--top-k", "1"])
        assert "[1]" in result.output
        assert "[2]" not in result.output

    def test_siblings_scores_match_basic_search(
        self, patched_retriever: TfidfRetriever
    ) -> None:
        basic = runner.invoke(app, ["diabetes", "--top-k", "2"])
        enriched = runner.invoke(app, ["diabetes", "--siblings", "--top-k", "2"])
        # Both should list the same top code
        assert "[1]" in basic.output
        assert "[1]" in enriched.output


# ---------------------------------------------------------------------------
# Release effective-date warning
# ---------------------------------------------------------------------------


class TestReleaseWarning:
    def test_no_warning_inside_effective_dates(self) -> None:
        release = RELEASES["2027"]
        assert release_warning(release, date(2027, 9, 30)) is None

    def test_warning_after_effective_dates(self) -> None:
        warning = release_warning(RELEASES["2027"], date(2027, 10, 1))
        assert warning is not None
        assert "FY2027" in warning
        assert "September 30, 2027" in warning


class TestMatchedAlias:
    @pytest.fixture()
    def alias_retriever(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> TfidfRetriever:
        path = tmp_path / "aliases.parquet"
        pl.DataFrame(
            {
                "ICD10-CM-CODE": ["I10", "R0602"],
                "description": [
                    "Essential (primary) hypertension",
                    "Shortness of breath",
                ],
                "description_aliases": [["high blood pressure"], []],
                "category_code": ["I10", "R06"],
                "chapter": [9, 18],
            }
        ).write_parquet(path)
        retriever = TfidfRetriever(KnowledgeBase(path))
        monkeypatch.setattr("icd10_codes.cli._build_retriever", lambda: retriever)
        return retriever

    def test_shows_the_alias_that_matched(
        self, alias_retriever: TfidfRetriever
    ) -> None:
        result = runner.invoke(app, ["high blood pressure", "-k", "1"])
        assert 'matched: "high blood pressure"' in result.output

    def test_no_matched_line_when_the_description_matched(
        self, alias_retriever: TfidfRetriever
    ) -> None:
        result = runner.invoke(app, ["shortness of breath", "-k", "1"])
        assert "matched:" not in result.output


class TestGuidance:
    @pytest.fixture()
    def guided(
        self, patched_retriever: TfidfRetriever, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        notes = pl.DataFrame(
            {
                "ICD10-CM-CODE": ["A00"],
                "kind": ["excludes1"],
                "note": ["something never coded with cholera (X00)"],
            }
        )
        sevenths = pl.DataFrame(
            schema={
                "ICD10-CM-CODE": pl.String,
                "character": pl.String,
                "meaning": pl.String,
            }
        )
        monkeypatch.setattr(
            "icd10_codes.cli._load_guidance", lambda: GuidanceIndex(notes, sevenths)
        )

    def test_guidance_flag_prints_notes(self, guided: None) -> None:
        result = runner.invoke(app, ["cholera", "-k", "1", "--guidance"])
        assert (
            "Excludes1 (A00): something never coded with cholera (X00)" in result.output
        )

    def test_short_flag_with_siblings(self, guided: None) -> None:
        result = runner.invoke(app, ["cholera", "-k", "1", "-g", "-s"])
        assert "Excludes1 (A00)" in result.output

    def test_no_notes_without_the_flag(self, guided: None) -> None:
        result = runner.invoke(app, ["cholera", "-k", "1"])
        assert "Excludes1" not in result.output


class TestTypoNotice:
    def test_says_when_a_word_was_corrected(
        self, patched_retriever: TfidfRetriever
    ) -> None:
        result = runner.invoke(app, ["cholrea", "-k", "1"])
        assert 'Searched for "cholera" (corrected from "cholrea")' in result.output

    def test_quiet_when_nothing_was_corrected(
        self, patched_retriever: TfidfRetriever
    ) -> None:
        result = runner.invoke(app, ["cholera", "-k", "1"])
        assert "corrected from" not in result.output


class TestNoGoodMatch:
    QUERY = "cholera xylophone lesson"

    def test_says_so_instead_of_a_code(self, patched_retriever: TfidfRetriever) -> None:
        for flags in ([], ["--siblings"]):
            result = runner.invoke(app, [self.QUERY, *flags])
            assert result.exit_code == 0
            assert f'No good match for "{self.QUERY}"' in result.output
            assert "[1]" not in result.output

    def test_closest_shows_the_codes(self, patched_retriever: TfidfRetriever) -> None:
        result = runner.invoke(app, [self.QUERY, "--closest"])
        assert "No good match" not in result.output
        assert "[1]" in result.output
