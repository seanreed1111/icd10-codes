"""The CDC Alphabetic Index's default code for a term, and putting it first in search."""

from pathlib import Path

import polars as pl
import pytest

from icd10_codes.cdc_files import CODE_COLUMN
from icd10_codes.index_defaults import (
    DefaultFirstRetriever,
    build_index_defaults,
    term_key,
)
from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.retriever import Bm25Retriever

INDEX_XML = """<?xml version="1.0" encoding="utf-8"?>
<ICD10CM.index>
  <letter>
    <title>A</title>
    <mainTerm>
      <title>Appendicitis<nemod>(pneumococcal) (retrocecal)</nemod></title>
      <code>K37</code>
      <term level="1"><title>acute</title><code>K35.80</code></term>
    </mainTerm>
    <mainTerm>
      <title>Calculus, calculi, calculous</title>
      <term level="1"><title>gallbladder</title><code>K80.20</code></term>
    </mainTerm>
    <mainTerm>
      <title>Cholelithiasis</title>
      <see>Calculus, gallbladder</see>
    </mainTerm>
    <mainTerm>
      <title>Gallstone</title>
      <term level="1"><title>specified NEC</title><code>K80.80</code></term>
    </mainTerm>
    <mainTerm>
      <title>Conjunctivitis</title>
      <term level="1">
        <title>acute</title>
        <term level="2"><title>mucopurulent</title><code>H10.02-</code></term>
      </term>
    </mainTerm>
    <mainTerm>
      <title>Pink</title>
      <term level="1"><title>eye</title><see>Conjunctivitis, acute, mucopurulent</see></term>
    </mainTerm>
    <mainTerm>
      <title>Cough</title>
      <code>R05.9</code>
    </mainTerm>
    <mainTerm>
      <title>Coughs</title>
      <code>R05.1</code>
    </mainTerm>
    <mainTerm>
      <title>Infection</title>
      <term level="1"><title>urinary<nemod>(tract)</nemod></title><code>N39.0</code></term>
    </mainTerm>
    <mainTerm>
      <title>Infarct, infarction</title>
      <term level="1">
        <title>myocardium, myocardial<nemod>(acute)</nemod></title><code>I21.9</code>
      </term>
    </mainTerm>
    <mainTerm>
      <title>Attack</title>
      <term level="1"><title>heart</title><see>infarct, myocardium</see></term>
    </mainTerm>
    <mainTerm>
      <title>Cancer</title>
      <term level="1"><title>unspecified site</title><code>C80.1</code></term>
    </mainTerm>
    <mainTerm>
      <title>Fracture, traumatic</title>
      <term level="1"><title>hip</title><code>S72.00-</code></term>
    </mainTerm>
    <mainTerm>
      <title>Flat</title>
      <term level="1">
        <title>foot<nemod>(painful)</nemod></title><seeAlso>Pes, planus</seeAlso>
      </term>
    </mainTerm>
    <mainTerm>
      <title>Pes</title>
      <term level="1"><title>planus</title><code>M21.4-</code></term>
    </mainTerm>
    <mainTerm>
      <title>Urinary tract infection</title>
      <code>N39.0</code>
    </mainTerm>
    <mainTerm>
      <title>Pharyngitis</title>
      <code>J02.9</code>
    </mainTerm>
  </letter>
</ICD10CM.index>
"""

CODES = [
    ("K37", "Unspecified appendicitis"),
    ("K3580", "Unspecified acute appendicitis"),
    ("K8020", "Calculus of gallbladder without cholecystitis without obstruction"),
    ("K8080", "Other cholelithiasis without obstruction"),
    ("H10021", "Other mucopurulent conjunctivitis, right eye"),
    ("H10029", "Other mucopurulent conjunctivitis, unspecified eye"),
    ("R059", "Cough, unspecified"),
    ("R051", "Acute cough"),
    ("J029", "Acute pharyngitis, unspecified"),
    ("J020", "Streptococcal pharyngitis"),
    ("N390", "Urinary tract infection, site not specified"),
    ("I219", "Acute myocardial infarction, unspecified"),
    ("C801", "Malignant (primary) neoplasm, unspecified"),
    ("M2140", "Flat foot [pes planus] (acquired), unspecified foot"),
    ("M2141", "Flat foot [pes planus] (acquired), right foot"),
    ("S72001A", "Fracture of unspecified part of neck of right femur, init"),
    ("S72009A", "Fracture of unspecified part of neck of unspecified femur, init"),
    (
        "S72009B",
        "Fracture of unspecified part of neck of unspecified femur, initial encounter "
        "for open fracture type I or II",
    ),
    (
        "S72009D",
        "Fracture of unspecified part of neck of unspecified femur, subsequent "
        "encounter for closed fracture",
    ),
]


@pytest.fixture()
def index_xml(tmp_path: Path) -> Path:
    path = tmp_path / "index.xml"
    path.write_text(INDEX_XML, encoding="utf-8")
    return path


@pytest.fixture()
def codes() -> pl.DataFrame:
    return pl.DataFrame(CODES, schema=[CODE_COLUMN, "description"], orient="row")


@pytest.fixture()
def defaults(index_xml: Path, codes: pl.DataFrame) -> dict[str, str]:
    table = build_index_defaults(index_xml, codes)
    return dict(zip(table["key"], table[CODE_COLUMN], strict=True))


def test_term_key_drops_plural_s_but_not_is_or_us() -> None:
    assert term_key("Gallstones") == term_key("gallstone") == "gallstone"
    assert term_key("Cholelithiasis") == "cholelithiasis"
    assert term_key("Calculus") == "calculus"
    assert term_key("pink eye") == term_key("Pink, eye") == "eye pink"


def test_term_key_keeps_single_letters_and_with() -> None:
    assert term_key("Influenza, A") == "a influenza"
    assert term_key("asthma with exacerbation") == "asthma exacerbation with"


def test_a_main_term_gives_its_own_code(defaults: dict[str, str]) -> None:
    assert defaults["appendicitis"] == "K37"
    assert defaults["acute appendicitis"] == "K3580"


def test_see_references_are_followed_by_the_short_main_term(
    defaults: dict[str, str],
) -> None:
    # "Calculus, calculi, calculous, gallbladder" is looked up as "Calculus, gallbladder"
    assert defaults["cholelithiasis"] == "K8020"
    assert defaults["calculus gallbladder"] == "K8020"


def test_a_partial_code_becomes_its_one_unspecified_child(
    defaults: dict[str, str],
) -> None:
    assert defaults["eye pink"] == "H10029"


def test_a_partial_code_becomes_its_least_detailed_initial_closed_code(
    defaults: dict[str, str],
) -> None:
    assert defaults["fracture hip"] == "S72009A"


def test_a_see_reference_matches_one_form_of_each_word(
    defaults: dict[str, str],
) -> None:
    assert defaults["attack heart"] == "I219"


def test_each_form_of_a_terms_words_gives_a_key(defaults: dict[str, str]) -> None:
    assert defaults["infarction myocardial"] == "I219"
    assert defaults["acute infarction myocardial"] == "I219"


def test_an_unspecified_site_gives_its_parents_code(defaults: dict[str, str]) -> None:
    assert defaults["cancer"] == "C801"


def test_a_see_also_gives_a_key_without_modifiers(defaults: dict[str, str]) -> None:
    assert defaults["flat foot"] == "M2140"
    assert "flat foot painful" not in defaults


def test_a_main_term_with_no_code_gives_nothing(defaults: dict[str, str]) -> None:
    assert "gallstone" not in defaults


def test_a_nonessential_modifier_gives_an_extra_key(defaults: dict[str, str]) -> None:
    assert defaults["infection urinary"] == "N390"
    assert defaults["infection tract urinary"] == "N390"


def test_a_modifier_key_never_replaces_a_key_of_a_terms_own_words(
    index_xml: Path, codes: pl.DataFrame
) -> None:
    table = build_index_defaults(index_xml, codes)
    terms = dict(zip(table["key"], table["term"], strict=True))
    # "Urinary tract infection" names these words itself, so its own term is kept
    assert terms["infection tract urinary"] == "Urinary tract infection"


def test_a_key_with_two_codes_is_dropped(defaults: dict[str, str]) -> None:
    # "Cough" and "Coughs" share the key "cough" but name different codes
    assert "cough" not in defaults


def test_held_out_terms_and_their_keys_are_left_out(
    index_xml: Path, codes: pl.DataFrame
) -> None:
    table = build_index_defaults(index_xml, codes, held_out={"appendicitis"})
    assert "appendicitis" not in set(table["key"])
    assert "acute appendicitis" in set(table["key"])


@pytest.fixture()
def wrapped(
    tmp_path: Path, index_xml: Path, codes: pl.DataFrame
) -> DefaultFirstRetriever:
    csv = tmp_path / "codes.csv"
    codes.with_columns(
        category_code=pl.col(CODE_COLUMN).str.slice(0, 3), chapter=pl.lit("1")
    ).write_csv(csv)
    kb = KnowledgeBase(csv)
    return DefaultFirstRetriever(
        Bm25Retriever(kb), kb, build_index_defaults(index_xml, codes)
    )


def test_the_default_code_comes_first(wrapped: DefaultFirstRetriever) -> None:
    results = wrapped.search("appendicitis", top_k=3)
    assert [r.code for r in results][:2] == ["K37", "K3580"]
    assert results[0].matched_text == "Appendicitis (CDC Index default)"
    assert [r.rank for r in results] == list(range(1, len(results) + 1))


def test_the_default_is_not_listed_twice(wrapped: DefaultFirstRetriever) -> None:
    codes = [r.code for r in wrapped.search("pharyngitis", top_k=5)]
    assert codes[0] == "J029"
    assert codes.count("J029") == 1


def test_a_query_with_no_default_keeps_the_inner_order(
    wrapped: DefaultFirstRetriever,
) -> None:
    assert wrapped.default_for("streptococcal pharyngitis") is None
    assert wrapped.search("streptococcal pharyngitis", top_k=1)[0].code == "J020"


def test_siblings_come_with_the_default(wrapped: DefaultFirstRetriever) -> None:
    first = wrapped.search_with_siblings("cholelithiasis", top_k=2)[0]
    assert first.code == "K8020"
    assert {s["code"] for s in first.siblings} == {"K8020", "K8080"}
