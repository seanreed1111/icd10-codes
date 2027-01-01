"""Coding guidance: notes gathered from a code's category and subcategories, and 7th characters."""

from pathlib import Path

import polars as pl

from icd10_codes.cdc_files import CODE_COLUMN, read_tabular_notes
from icd10_codes.guidance import GuidanceIndex, GuidanceNote, SeventhCharacter, with_dot

TABULAR_XML = """<ICD10CM.tabular>
  <chapter>
    <name>19</name>
    <desc>Injury (S00-T88)</desc>
    <useAdditionalCode><note>chapter-level note, not included</note></useAdditionalCode>
    <section id="S70-S79">
      <desc>Injuries to the hip and thigh (S70-S79)</desc>
      <diag>
        <name>S72</name>
        <desc>Fracture of femur</desc>
        <excludes1><note>traumatic amputation of hip and thigh (S78.-)</note></excludes1>
        <excludes2>
          <note>fracture of lower leg and ankle (S82.-)</note>
        </excludes2>
        <sevenChrNote><note>The appropriate 7th character is to be added:</note></sevenChrNote>
        <sevenChrDef>
          <extension char="A">initial encounter for closed fracture</extension>
          <extension char="S">sequela</extension>
        </sevenChrDef>
        <diag>
          <name>S72.0</name>
          <desc>Fracture of head and neck of femur</desc>
          <excludes2><note>physeal fracture of upper end of femur (S79.0-)</note></excludes2>
          <codeAlso><note>any associated injury</note></codeAlso>
          <diag>
            <name>S72.00</name>
            <desc>Fracture of unspecified part of neck of femur</desc>
          </diag>
        </diag>
      </diag>
    </section>
  </chapter>
</ICD10CM.tabular>
"""


def _index(tmp_path: Path) -> GuidanceIndex:
    path = tmp_path / "tabular.xml"
    path.write_text(TABULAR_XML)
    return GuidanceIndex(*read_tabular_notes(path))


def test_read_tabular_notes(tmp_path: Path) -> None:
    path = tmp_path / "tabular.xml"
    path.write_text(TABULAR_XML)
    notes, sevenths = read_tabular_notes(path)
    assert notes.rows() == [
        ("S72", "excludes1", "traumatic amputation of hip and thigh (S78.-)"),
        ("S72", "excludes2", "fracture of lower leg and ankle (S82.-)"),
        ("S720", "excludes2", "physeal fracture of upper end of femur (S79.0-)"),
        ("S720", "codeAlso", "any associated injury"),
    ]
    assert sevenths.rows() == [
        ("S72", "A", "initial encounter for closed fracture"),
        ("S72", "S", "sequela"),
    ]


def test_guidance_gathers_notes_from_every_level_above_the_code(tmp_path: Path) -> None:
    found = _index(tmp_path).for_code("S72009A")
    assert found.notes == [
        GuidanceNote(
            "excludes1", "S72", "traumatic amputation of hip and thigh (S78.-)"
        ),
        GuidanceNote("excludes2", "S72", "fracture of lower leg and ankle (S82.-)"),
        GuidanceNote(
            "excludes2", "S72.0", "physeal fracture of upper end of femur (S79.0-)"
        ),
        GuidanceNote("codeAlso", "S72.0", "any associated injury"),
    ]
    assert found.notes[3].label == "Code also"
    assert found.seventh_character == SeventhCharacter(
        "A", "initial encounter for closed fracture", "S72"
    )


def test_no_seventh_character_for_shorter_codes_or_unknown_characters(
    tmp_path: Path,
) -> None:
    index = _index(tmp_path)
    assert index.for_code("S7200").seventh_character is None
    assert index.for_code("S72009Z").seventh_character is None


def test_a_code_with_no_notes_gets_empty_guidance() -> None:
    empty = pl.DataFrame(
        schema={CODE_COLUMN: pl.String, "kind": pl.String, "note": pl.String}
    )
    sevenths = pl.DataFrame(
        schema={CODE_COLUMN: pl.String, "character": pl.String, "meaning": pl.String}
    )
    found = GuidanceIndex(empty, sevenths).for_code("A000")
    assert found.notes == []
    assert found.seventh_character is None


def test_with_dot() -> None:
    assert with_dot("S72009A") == "S72.009A"
    assert with_dot("I10") == "I10"
