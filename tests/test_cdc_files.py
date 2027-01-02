"""Parsing the CDC/NCHS release files: codes .txt and tabular XML."""

from pathlib import Path

import polars as pl
import pytest

from icd10_codes.cdc_files import (
    diff_codes,
    enrich_codes,
    read_codes_txt,
    read_drug_entries,
    read_neoplasm_entries,
    read_tabular_xml,
)

RELEASE_DIR = Path(__file__).parent / "data" / "release"


def test_read_codes_txt() -> None:
    codes = read_codes_txt(RELEASE_DIR / "codes.txt")
    assert codes.columns == ["ICD10-CM-CODE", "description"]
    assert codes.height == 5
    assert codes.row(3) == ("I10", "Essential (primary) hypertension")


def test_read_codes_txt_rejects_line_without_description(tmp_path: Path) -> None:
    bad = tmp_path / "codes.txt"
    bad.write_text("A000    Cholera\nA001\n")
    with pytest.raises(ValueError, match="codes.txt:2"):
        read_codes_txt(bad)


def test_read_tabular_xml() -> None:
    chapters, sections, categories = read_tabular_xml(RELEASE_DIR / "tabular.xml")
    assert chapters.rows() == [
        (1, "Certain infectious and parasitic diseases (A00-B99)"),
        (9, "Diseases of the circulatory system (I00-I99)"),
    ]
    assert sections.rows() == [
        ("A00-A09", 1, "Intestinal infectious diseases (A00-A09)"),
        ("I10-I1A", 9, "Hypertensive diseases (I10-I1A)"),
    ]
    # Only 3-character categories, with whitespace inside descriptions collapsed.
    assert categories.rows() == [
        ("A00", "Cholera", "A00-A09", 1),
        ("I10", "Essential (primary) hypertension", "I10-I1A", 9),
        ("I11", "Hypertensive heart disease", "I10-I1A", 9),
    ]


def test_enrich_codes_joins_category_section_chapter() -> None:
    codes = read_codes_txt(RELEASE_DIR / "codes.txt")
    _, _, categories = read_tabular_xml(RELEASE_DIR / "tabular.xml")
    enriched = enrich_codes(codes, categories)
    assert enriched.columns == [
        "ICD10-CM-CODE",
        "description",
        "category_code",
        "category_description",
        "section",
        "chapter",
    ]
    assert enriched.filter(pl.col("ICD10-CM-CODE") == "I110").row(0) == (
        "I110",
        "Hypertensive heart disease with heart failure",
        "I11",
        "Hypertensive heart disease",
        "I10-I1A",
        9,
    )


def test_enrich_codes_rejects_code_without_category() -> None:
    codes = pl.DataFrame({"ICD10-CM-CODE": ["Z999"], "description": ["Made up"]})
    _, _, categories = read_tabular_xml(RELEASE_DIR / "tabular.xml")
    with pytest.raises(ValueError, match="Z999"):
        enrich_codes(codes, categories)


def test_diff_codes() -> None:
    old = pl.DataFrame(
        {"ICD10-CM-CODE": ["A000", "A001", "A009"], "description": ["a", "b", "c"]}
    )
    new = pl.DataFrame(
        {"ICD10-CM-CODE": ["A000", "A009", "A010"], "description": ["a", "c2", "d"]}
    )
    changes = diff_codes(old, new)
    assert changes["added"].rows() == [("A010", "d")]
    assert changes["deleted"].rows() == [("A001", "b")]
    assert changes["revised"].rows() == [("A009", "c", "c2")]


def test_read_tabular_xml_finds_categories_nested_in_another_diag(
    tmp_path: Path,
) -> None:
    # The FY2027 file puts J4B inside the J47 diag instead of directly under the section.
    xml = tmp_path / "tabular.xml"
    xml.write_text(
        """<ICD10CM.tabular>
  <chapter>
    <name>10</name>
    <desc>Diseases of the respiratory system (J00-J99)</desc>
    <section id="J40-J4A">
      <desc>Chronic lower respiratory diseases (J40-J4A)</desc>
      <diag>
        <name>J47</name>
        <desc>Bronchiectasis</desc>
        <diag><name>J47.9</name><desc>Bronchiectasis, uncomplicated</desc></diag>
        <diag>
          <name>J4B</name>
          <desc>Pulmonary mycetoma</desc>
        </diag>
      </diag>
    </section>
  </chapter>
</ICD10CM.tabular>
"""
    )
    _, _, categories = read_tabular_xml(xml)
    assert categories.rows() == [
        ("J47", "Bronchiectasis", "J40-J4A", 10),
        ("J4B", "Pulmonary mycetoma", "J40-J4A", 10),
    ]


def test_read_neoplasm_entries_gives_a_term_for_each_behavior() -> None:
    entries = read_neoplasm_entries(RELEASE_DIR / "neoplasm.xml")
    codes = dict(zip(entries["term"], entries["ICD10-CM-CODE"], strict=True))
    assert codes["Neoplasm, malignant"] == "C801"
    assert codes["Neoplasm, malignant, brain NEC"] == "C719"
    assert codes["Neoplasm, unspecified behavior, brain NEC"] == "D496"
    assert "Neoplasm, in situ, brain NEC" not in codes  # the table has a dash there
    cervix = entries.filter(pl.col("term") == "Neoplasm, in situ, cervix").row(
        0, named=True
    )
    assert cervix["titles"] == ["Neoplasm", "in situ", "cervix"]
    assert cervix["modifiers"] == ["cervical", "uteri"]


def test_a_neoplasm_site_that_points_to_another_keeps_the_behavior() -> None:
    entries = read_neoplasm_entries(RELEASE_DIR / "neoplasm.xml")
    sees = dict(zip(entries["term"], entries["see"], strict=True))
    assert sees["Neoplasm, benign, cerebrum"] == "Neoplasm, brain, benign"


def test_read_drug_entries_keeps_only_accidental_poisoning() -> None:
    entries = read_drug_entries(RELEASE_DIR / "drugs.xml")
    assert entries.select("term", "ICD10-CM-CODE").rows() == [
        ("Poisoning, Opiate NEC", "T40601"),
        ("Poisoning, Opiate NEC, antagonists", "T507X1"),
        ("Poisoning, Spider", "T63391"),
        ("Poisoning, Venom, venomous, scorpion", "T632X1"),
        ("Poisoning, Venom, venomous, spider", "T63301"),
    ]
