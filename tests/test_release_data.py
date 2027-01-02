"""Checks on the committed data for the default release."""

import json
from pathlib import Path

import polars as pl
import pytest

from icd10_codes.cdc_files import CODE_COLUMN, read_codes_txt
from icd10_codes.guidance import GuidanceIndex
from icd10_codes.index_defaults import term_key
from icd10_codes.settings import Settings

TEST_CASES = Path(__file__).parent / "data" / "test_v1.json"


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings(_env_file=None)


@pytest.fixture(scope="module")
def enriched(settings: Settings) -> pl.DataFrame:
    return pl.read_parquet(settings.codes_path)


def test_enriched_matches_raw_codes(settings: Settings, enriched: pl.DataFrame) -> None:
    raw = read_codes_txt(settings.raw_dir / "codes.txt")
    assert enriched.height == raw.height
    assert set(enriched[CODE_COLUMN]) == set(raw[CODE_COLUMN])


def test_every_code_has_a_category_section_and_chapter(enriched: pl.DataFrame) -> None:
    for column in ("category_code", "category_description", "section", "chapter"):
        assert enriched[column].null_count() == 0, column


def test_every_test_v1_code_is_in_the_release(enriched: pl.DataFrame) -> None:
    expected = {case["expected_code"] for case in json.loads(TEST_CASES.read_text())}
    missing = expected - set(enriched[CODE_COLUMN])
    assert not missing, f"test_v1.json codes not in this release: {sorted(missing)}"


def test_processed_tables_exist(settings: Settings) -> None:
    for name in (
        "categories.csv",
        "sections.csv",
        "chapters.csv",
        "index-defaults.parquet",
        "index-words.parquet",
    ):
        assert (settings.processed_dir / name).is_file(), name


@pytest.mark.parametrize("name", ["lay-phrases.jsonl", "index-terms-heldout.jsonl"])
def test_benchmark_cases_use_codes_in_the_release(
    settings: Settings, enriched: pl.DataFrame, name: str
) -> None:
    rows = [
        json.loads(line)
        for line in (settings.benchmark_dir / name).read_text().splitlines()
    ]
    phrases = [row["phrase"] for row in rows]
    assert len(phrases) == len(set(phrases)), f"{name} repeats a phrase"
    codes = {code for row in rows for code in row["codes"]}
    missing = codes - set(enriched[CODE_COLUMN])
    assert not missing, f"{name} codes not in this release: {sorted(missing)}"


def test_held_out_index_terms_are_not_aliases(
    settings: Settings, enriched: pl.DataFrame
) -> None:
    held_out = {
        json.loads(line)["phrase"].lower()
        for line in (settings.benchmark_dir / "index-terms-heldout.jsonl")
        .read_text()
        .splitlines()
    }
    aliases = {
        a.lower() for row in enriched["description_aliases"].to_list() for a in row
    }
    leaked = held_out & aliases
    assert not leaked, f"held-out benchmark terms in the aliases: {sorted(leaked)[:5]}"


def test_held_out_index_terms_have_no_index_default(settings: Settings) -> None:
    held_out = {
        term_key(json.loads(line)["phrase"])
        for line in (settings.benchmark_dir / "index-terms-heldout.jsonl")
        .read_text()
        .splitlines()
    }
    keys = set(pl.read_parquet(settings.index_defaults_path)["key"])
    leaked = held_out & keys
    assert not leaked, (
        f"held-out benchmark terms in the Index defaults: {sorted(leaked)[:5]}"
    )


def test_family_history_codes_are_in_the_release(
    settings: Settings, enriched: pl.DataFrame
) -> None:
    table = pl.read_parquet(settings.family_history_path)
    codes = set(enriched[CODE_COLUMN])
    assert set(table[CODE_COLUMN]) <= codes
    assert set(table["family_history_code"]) <= codes
    assert set(table["family_history_code"].str.slice(0, 3)) == {
        "Z80",
        "Z81",
        "Z82",
        "Z83",
        "Z84",
    }


def test_coding_notes_cover_a_known_code(settings: Settings) -> None:
    found = GuidanceIndex.from_files(
        settings.notes_path, settings.seventh_characters_path
    ).for_code("S72009A")
    assert found.seventh_character is not None
    assert found.seventh_character.meaning == "initial encounter for closed fracture"
    assert any(note.kind == "excludes1" for note in found.notes)
