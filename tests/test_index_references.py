"""Following the Alphabetic Index's "see" references through its term tree."""

from pathlib import Path

import pytest

from icd10_codes.cdc_files import read_index_entries
from icd10_codes.index_references import (
    IndexReferences,
    reference_parts,
    word_forms,
)

INDEX_XML = """<?xml version="1.0" encoding="utf-8"?>
<ICD10CM.index>
  <letter>
    <title>A</title>
    <mainTerm>
      <title>Attack, attacks</title>
      <term level="1"><title>heart</title><see>infarct,  myocardium</see></term>
    </mainTerm>
    <mainTerm>
      <title>Infarct, infarction</title>
      <term level="1">
        <title>myocardium, myocardial<nemod>(acute)</nemod></title><code>I21.9</code>
      </term>
    </mainTerm>
    <mainTerm>
      <title>Fracture, pathological</title>
      <term level="1"><title>hip</title><code>M84.459</code></term>
    </mainTerm>
    <mainTerm>
      <title>Fracture, traumatic</title>
      <code>T14.8</code>
      <term level="1"><title>hip</title><see>Fracture, femur, neck</see></term>
      <term level="1">
        <title>femur, femoral</title>
        <term level="2"><title>neck</title><see>Fracture, femur, upper end, neck</see></term>
        <term level="2">
          <title>upper end</title>
          <term level="3"><title>neck</title><code>S72.00-</code></term>
        </term>
      </term>
    </mainTerm>
    <mainTerm>
      <title>Ulcer, ulcerated</title>
      <term level="1">
        <title>pressure</title><code>L89.9-</code>
        <term level="2"><title>heel</title><code>L89.6-</code></term>
      </term>
    </mainTerm>
    <mainTerm>
      <title>Flat</title>
      <term level="1">
        <title>foot<nemod>(acquired)</nemod></title>
        <seeAlso>Deformity, limb, flat foot</seeAlso>
      </term>
    </mainTerm>
    <mainTerm>
      <title>Deformity</title>
      <term level="1">
        <title>limb</title>
        <term level="2"><title>flat foot</title><code>M21.4-</code></term>
        <term level="2"><title>clubfoot NEC</title><code>Q66.89</code></term>
      </term>
    </mainTerm>
    <mainTerm><title>Loop</title><see>Ring</see></mainTerm>
    <mainTerm><title>Ring</title><see>Loop</see></mainTerm>
    <mainTerm>
      <title>Cancer<nemod>(o)</nemod>phobia</title><code>F45.29</code>
    </mainTerm>
    <mainTerm>
      <title>Cat</title>
      <term level="1">
        <title>autonomic<nemod>(poly)</nemod>neuropathy</title><code>G90.9</code>
      </term>
      <term level="1"><title>liver<nemod>(diffuse)</nemod> NEC</title><code>K76.9</code></term>
      <term level="1"><title>drug<nemod>(any)</nemod>-induced</title><code>T50.9</code></term>
    </mainTerm>
  </letter>
</ICD10CM.index>
"""


@pytest.fixture()
def index_xml(tmp_path: Path) -> Path:
    path = tmp_path / "index.xml"
    path.write_text(INDEX_XML, encoding="utf-8")
    return path


@pytest.fixture()
def references(index_xml: Path) -> IndexReferences:
    return IndexReferences(read_index_entries(index_xml))


@pytest.mark.parametrize(
    ("reference", "code"),
    [
        ("infarct, myocardium", "I219"),  # one form of each title's words
        ("Infarction, myocardial", "I219"),
        ("Attack, heart", "I219"),  # a reference to a reference
        ("Fracture, hip", "S7200"),  # traumatic, not pathological
        ("Fracture", "T148"),
        ("Fracture, pathological, hip", "M84459"),
        ("Ulcer, pressure, by site", "L899"),  # "by site" asks for a subterm
        ("Flat, foot", "M214"),  # has only a "see also"
        ("Deformity, limb, clubfoot", "Q6689"),  # titled "clubfoot NEC"
        ("Ulcer, pressure, by site and stage", "L899"),
        ("condition", None),
        ("Fracture, elbow", None),
        ("Loop", None),  # never ends
    ],
)
def test_code_for(
    references: IndexReferences, reference: str, code: str | None
) -> None:
    assert references.code_for(reference) == code


@pytest.mark.parametrize(
    ("title", "forms"),
    [
        ("myocardium, myocardial", ["myocardium", "myocardial"]),
        ("back, lower", ["back, lower"]),
        ("tympanum, tympanic membrane", ["tympanum, tympanic membrane"]),
        ("hip", ["hip"]),
        ("Tear, torn", ["Tear", "torn"]),  # forms that start with other letters
        ("tooth, teeth", ["tooth", "teeth"]),
    ],
)
def test_word_forms(title: str, forms: list[str]) -> None:
    assert word_forms(title) == forms


def test_a_title_keeps_text_that_runs_on_from_its_modifier(index_xml: Path) -> None:
    terms = read_index_entries(index_xml)["term"].to_list()
    assert "Cancerphobia" in terms
    assert "Cancer" not in terms
    assert "Cat, autonomic neuropathy" in terms
    assert "Cat, drug-induced" in terms
    assert "Cat, liver" in terms  # a separate word after the modifier is left out


def test_a_reference_goes_on_to_the_subterm_it_came_from(
    references: IndexReferences,
) -> None:
    assert references.code_for("Ulcer, pressure", "heel") == "L896"
    assert references.code_for("Ulcer, pressure", "elbow") == "L899"


@pytest.mark.parametrize(
    "reference", ["Neoplasm, bone, malignant", "Neoplasm, malignant, bone, by site"]
)
def test_a_neoplasm_reference_names_its_behavior_second(reference: str) -> None:
    assert reference_parts(reference) == ["neoplasm", "malignant", "bone"]


def test_leads_somewhere(references: IndexReferences) -> None:
    assert references.leads_somewhere("Ulcer, pressure")
    assert references.leads_somewhere("Ulcer, by site")  # the term is there, no code
    assert not references.leads_somewhere("condition")
