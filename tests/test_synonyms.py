"""Building description_aliases from tabular inclusion terms and the Alphabetic Index."""

import json
from pathlib import Path

import polars as pl
import pytest

from icd10_codes.cdc_files import (
    CODE_COLUMN,
    read_index_entries,
    read_tabular_inclusion_terms,
)
from icd10_codes.synonyms import (
    build_aliases,
    load_held_out_terms,
    resolve_see_references,
)

TABULAR_XML = """<ICD10CM.tabular>
  <chapter>
    <name>9</name>
    <desc>Diseases of the circulatory system (I00-I99)</desc>
    <section id="I10-I1A">
      <desc>Hypertensive diseases (I10-I1A)</desc>
      <diag>
        <name>I10</name>
        <desc>Essential (primary) hypertension</desc>
        <includes>
          <note>high blood pressure</note>
          <note>hypertension (arterial)
            (benign)</note>
        </includes>
      </diag>
      <diag>
        <name>I11</name>
        <desc>Hypertensive heart disease</desc>
        <inclusionTerm>
          <note>any condition in I50.- due to hypertension</note>
        </inclusionTerm>
        <diag>
          <name>I11.0</name>
          <desc>Hypertensive heart disease with heart failure</desc>
          <inclusionTerm><note>Hypertensive heart failure</note></inclusionTerm>
        </diag>
        <diag>
          <name>I11.9</name>
          <desc>Hypertensive heart disease without heart failure</desc>
        </diag>
      </diag>
    </section>
  </chapter>
</ICD10CM.tabular>
"""

INDEX_XML = """<?xml version="1.0" encoding="utf-8"?>
<ICD10CM.index>
  <letter>
    <title>H</title>
    <mainTerm>
      <title>Hypertension, hypertensive<nemod>(accelerated) (benign)</nemod></title>
      <code>I10</code>
      <term level="1">
        <title>heart<nemod>(disease)</nemod></title>
        <code>I11.-</code>
      </term>
    </mainTerm>
    <mainTerm>
      <title>HBP</title>
      <see>Hypertension, hypertensive</see>
    </mainTerm>
    <mainTerm>
      <title>Hyperpiesia</title>
      <see>condition</see>
    </mainTerm>
    <mainTerm>
      <title>Essential hypertension</title>
      <code>I10</code>
    </mainTerm>
  </letter>
</ICD10CM.index>
"""

CODES = pl.DataFrame(
    {
        CODE_COLUMN: ["I10", "I110", "I119"],
        "description": [
            "Essential (primary) hypertension",
            "Hypertensive heart disease with heart failure",
            "Hypertensive heart disease without heart failure",
        ],
    }
)


@pytest.fixture()
def files(tmp_path: Path) -> tuple[Path, Path]:
    tabular = tmp_path / "tabular.xml"
    index = tmp_path / "index.xml"
    tabular.write_text(TABULAR_XML)
    index.write_text(INDEX_XML)
    return tabular, index


def test_read_tabular_inclusion_terms(files: tuple[Path, Path]) -> None:
    terms = read_tabular_inclusion_terms(files[0])
    assert terms.rows() == [
        ("high blood pressure", "I10"),
        ("hypertension (arterial) (benign)", "I10"),
        ("any condition in I50.- due to hypertension", "I11"),
        ("Hypertensive heart failure", "I110"),
    ]


def test_read_index_entries_keeps_codes_and_see_references(
    files: tuple[Path, Path],
) -> None:
    entries = read_index_entries(files[1])
    assert entries.select("term", CODE_COLUMN, "see").rows() == [
        ("Hypertension, hypertensive", "I10", None),
        ("Hypertension, hypertensive, heart", "I11", None),
        ("HBP", None, "Hypertension, hypertensive"),
        ("Hyperpiesia", None, "condition"),
        ("Essential hypertension", "I10", None),
    ]


def test_read_index_entries_keeps_nonessential_modifiers(
    files: tuple[Path, Path],
) -> None:
    modifiers = read_index_entries(files[1])["modifiers"].to_list()
    assert modifiers[0] == ["accelerated", "benign"]
    assert modifiers[1] == ["accelerated", "benign", "disease"]  # the path's, once each


def test_read_index_entries_lookup_cuts_the_main_term_to_its_first_part(
    files: tuple[Path, Path],
) -> None:
    lookups = read_index_entries(files[1])["lookup"].to_list()
    assert lookups[:2] == ["Hypertension", "Hypertension, heart"]


def test_resolve_see_references_follows_exact_targets_only(
    files: tuple[Path, Path],
) -> None:
    resolved = resolve_see_references(read_index_entries(files[1]))
    assert ("HBP", "I10") in resolved.rows()
    assert "Hyperpiesia" not in resolved["term"].to_list()


def test_build_aliases(files: tuple[Path, Path]) -> None:
    aliases = build_aliases(*files, CODES)
    by_code = dict(
        zip(aliases[CODE_COLUMN], aliases["description_aliases"].to_list(), strict=True)
    )
    assert by_code["I10"] == [
        "high blood pressure",
        "hypertension",  # the same, rewritten by the everyday word list
        "hypertension (arterial) (benign)",
        "Hypertension, hypertensive",
        "Essential hypertension",
        "HBP",  # from "see Hypertension, hypertensive"
    ]
    # Category-level and partial-code terms go to every billable code under them.
    assert by_code["I110"] == [
        "any condition in I50.- due to hypertension",
        "Hypertensive heart failure",
        "Hypertension, hypertensive, heart",
    ]
    assert by_code["I119"] == [
        "any condition in I50.- due to hypertension",
        "Hypertension, hypertensive, heart",
    ]


def test_an_alias_with_an_everyday_word_is_also_kept_rewritten(tmp_path: Path) -> None:
    tabular = tmp_path / "tabular.xml"
    index = tmp_path / "index.xml"
    tabular.write_text("<ICD10CM.tabular></ICD10CM.tabular>")
    index.write_text(
        "<ICD10CM.index><mainTerm><title>Cancer</title>"
        "<term><title>breast</title><code>C50.91-</code></term>"
        "<term><title>lung</title><code>C34.90</code></term></mainTerm></ICD10CM.index>"
    )
    codes = pl.DataFrame(
        {CODE_COLUMN: ["C50919", "C3490"], "description": ["Breast", "Lung"]}
    )
    aliases = build_aliases(
        tabular, index, codes, held_out={"malignant neoplasm, lung"}
    )
    assert aliases["description_aliases"].to_list() == [
        ["Cancer, breast", "malignant neoplasm, breast"],
        ["Cancer, lung"],
    ]


def test_build_aliases_leaves_out_held_out_terms_and_descriptions(
    files: tuple[Path, Path],
) -> None:
    codes = CODES.with_columns(
        pl.when(pl.col(CODE_COLUMN) == "I10")
        .then(pl.lit("High blood pressure"))
        .otherwise(pl.col("description"))
        .alias("description")
    )
    aliases = build_aliases(*files, codes, held_out={"essential hypertension"})
    i10 = aliases.filter(pl.col(CODE_COLUMN) == "I10")["description_aliases"][
        0
    ].to_list()
    assert "high blood pressure" not in i10  # same as the description, ignoring case
    assert "Essential hypertension" not in i10  # held out for the benchmark
    assert aliases.schema["description_aliases"] == pl.List(pl.String)


def test_load_held_out_terms(tmp_path: Path) -> None:
    path = tmp_path / "held.jsonl"
    path.write_text(json.dumps({"phrase": "Abscess, Brain", "codes": ["G060"]}) + "\n")
    assert load_held_out_terms(path) == {"abscess, brain"}
    assert load_held_out_terms(tmp_path / "missing.jsonl") == set()
