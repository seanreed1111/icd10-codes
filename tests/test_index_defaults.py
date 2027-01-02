"""The CDC Alphabetic Index's default code for a term, and putting it first in search."""

from pathlib import Path

import polars as pl
import pytest

from icd10_codes.cdc_files import (
    CODE_COLUMN,
    read_drug_entries,
    read_index_entries,
    read_neoplasm_entries,
)
from icd10_codes.index_defaults import (
    DefaultFirstRetriever,
    build_index_defaults,
    build_index_words,
    term_key,
)
from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.retriever import Bm25Retriever

RELEASE_DIR = Path(__file__).parent / "data" / "release"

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
      <term level="1"><title>collar bone</title><code>S42.00-</code></term>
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
      <title>Hypertension</title>
      <code>I10</code>
    </mainTerm>
    <mainTerm>
      <title>Urgency</title>
      <term level="1"><title>hypertensive</title><see>Hypertension</see></term>
    </mainTerm>
    <mainTerm>
      <title>Pain</title>
      <term level="1"><title>foot</title><see>Pain, limb, lower</see></term>
      <term level="1"><title>muscle</title><code>M79.10</code></term>
      <term level="1"><title>limb</title>
        <term level="2"><title>lower</title><code>M79.60-</code>
          <term level="3"><title>foot</title><code>M79.67-</code></term>
        </term>
      </term>
    </mainTerm>
    <mainTerm><title>Ache</title><see>Pain</see></mainTerm>
    <mainTerm><title>Earache</title><subcat>H92.0</subcat></mainTerm>
    <mainTerm><title>Bedwetting</title><code>R32</code></mainTerm>
    <mainTerm><title>Sprain</title>
      <term level="1"><title>wrist</title><code>S63.50-</code></term>
    </mainTerm>
    <mainTerm><title>Syndrome</title>
      <term level="1"><title>dry eye</title><code>H04.12-</code></term>
      <term level="1"><title>heart</title><code>I21.9</code></term>
    </mainTerm>
    <mainTerm><title>Disease, diseased</title>
      <term level="1"><title>Alzheimer's</title><code>G30.9</code></term>
    </mainTerm>
    <mainTerm><title>Tumor</title>
      <seeAlso>Neoplasm, unspecified behavior, by site</seeAlso>
    </mainTerm>
    <mainTerm><title>Torsion</title>
      <term level="1"><title>testis, testicular</title><code>N44.00</code></term>
      <term level="1"><title>cervix, cervical</title><code>N88.8</code></term>
    </mainTerm>
    <mainTerm>
      <title>Poisoning</title>
      <term level="1"><title>opiate</title><code>K37</code></term>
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
    ("T63391A", "Toxic effect of venom of other spider, accidental, initial encounter"),
    (
        "T63301A",
        "Toxic effect of unspecified spider venom, accidental, initial encounter",
    ),
    ("T632X1A", "Toxic effect of venom of scorpion, accidental, initial encounter"),
    ("H04121", "Dry eye syndrome of right lacrimal gland"),
    ("H04129", "Dry eye syndrome of unspecified lacrimal gland"),
    ("G309", "Alzheimer's disease, unspecified"),
    ("S63509A", "Unspecified sprain of unspecified wrist, initial encounter"),
    ("S42009A", "Fracture of unspecified part of unspecified clavicle, init"),
    ("R32", "Unspecified urinary incontinence"),
    ("H9209", "Otalgia, unspecified ear"),
    ("I10", "Essential (primary) hypertension"),
    ("I160", "Hypertensive urgency"),
    ("M7910", "Myalgia, unspecified site"),
    ("M79606", "Pain in leg, unspecified"),
    ("M79671", "Pain in right foot"),
    ("M79673", "Pain in unspecified foot"),
    ("M79676", "Pain in unspecified toe(s)"),
    ("M238X9", "Other internal derangements of unspecified knee"),
    ("N4400", "Torsion of testis, unspecified"),
    ("N888", "Other specified noninflammatory disorders of cervix uteri"),
    ("C719", "Malignant neoplasm of brain, unspecified"),
    ("D496", "Neoplasm of unspecified behavior of brain"),
    ("D499", "Neoplasm of unspecified behavior of unspecified site"),
    ("C9500", "Acute leukemia of unspecified cell type not having achieved remission"),
    ("C9501", "Acute leukemia of unspecified cell type, in remission"),
    ("T40601A", "Poisoning by unspecified narcotics, accidental, initial encounter"),
    ("T40601D", "Poisoning by unspecified narcotics, accidental, subsequent encounter"),
    (
        "T507X1A",
        "Poisoning by opioid receptor antagonists, accidental, initial encounter",
    ),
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
def entries(index_xml: Path) -> pl.DataFrame:
    return pl.concat(
        [
            read_index_entries(index_xml),
            read_neoplasm_entries(RELEASE_DIR / "neoplasm.xml"),
        ]
    )


@pytest.fixture()
def defaults(entries: pl.DataFrame, codes: pl.DataFrame) -> dict[str, str]:
    table = build_index_defaults(entries, codes)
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
    entries: pl.DataFrame, codes: pl.DataFrame
) -> None:
    table = build_index_defaults(entries, codes)
    terms = dict(zip(table["key"], table["term"], strict=True))
    # "Urinary tract infection" names these words itself, so its own term is kept
    assert terms["infection tract urinary"] == "Urinary tract infection"


def test_a_key_with_two_codes_is_dropped(defaults: dict[str, str]) -> None:
    # "Cough" and "Coughs" share the key "cough" but name different codes
    assert "cough" not in defaults


def test_an_inclusion_term_gives_a_key(
    entries: pl.DataFrame, codes: pl.DataFrame
) -> None:
    inclusion = pl.DataFrame(
        [
            ("Snapping knee", "M238"),
            ("Cough", "J029"),  # the Index's own terms win
            ("Sore throat NOS", "J02"),  # a whole category names no default
            ("Held-out phrase", "I10"),
        ],
        schema=["term", CODE_COLUMN],
        orient="row",
    )
    table = build_index_defaults(entries, codes, {"held-out phrase"}, inclusion)
    found = dict(zip(table["key"], table[CODE_COLUMN], strict=True))
    assert found[term_key("snapping knee")] == "M238X9"
    assert term_key("cough") not in found
    assert term_key("sore throat") not in found
    assert term_key("held-out phrase") not in found


def test_a_see_goes_on_to_the_same_subterm_and_its_own_code(
    defaults: dict[str, str],
) -> None:
    # M79.67- has an unspecified foot and an unspecified toe
    assert defaults["foot pain"] == "M79673"


def test_a_reference_never_takes_a_codes_own_description(
    defaults: dict[str, str],
) -> None:
    assert defaults.get(term_key("hypertensive urgency")) != "I10"


def test_nec_is_left_out_of_a_key(defaults: dict[str, str]) -> None:
    assert defaults[term_key("malignant neoplasm brain")] == "C719"


def test_the_drug_table_only_fills_gaps(
    entries: pl.DataFrame, codes: pl.DataFrame
) -> None:
    drugs = read_drug_entries(RELEASE_DIR / "drugs.xml")
    table = build_index_defaults(entries, codes, drugs=drugs)
    found = dict(zip(table["key"], table[CODE_COLUMN], strict=True))
    assert found[term_key("opiate antagonists NEC poisoning")] == "T507X1A"
    assert found[term_key("opiate poisoning")] == "K37"  # the Index's own term


def test_an_animals_bite_or_sting_needs_no_poisoning(
    entries: pl.DataFrame, codes: pl.DataFrame
) -> None:
    drugs = read_drug_entries(RELEASE_DIR / "drugs.xml")
    table = build_index_defaults(entries, codes, drugs=drugs)
    found = dict(zip(table["key"], table[CODE_COLUMN], strict=True))
    # "Spider (bite) (venom)" itself goes before "Venom, venomous (bite) (sting), spider"
    assert found[term_key("spider bite")] == "T63391A"
    assert found[term_key("scorpion sting")] == "T632X1A"


def test_a_syndrome_or_a_named_disease_is_found_without_that_word(
    defaults: dict[str, str],
) -> None:
    assert defaults[term_key("dry eyes")] == "H04129"
    assert defaults[term_key("Alzheimer's")] == "G309"
    assert "heart" not in defaults  # one plain word says too little


def test_a_term_with_only_a_subcategory_has_a_default(
    defaults: dict[str, str],
) -> None:
    assert defaults["earache"] == "H9209"


def test_held_out_terms_and_their_keys_are_left_out(
    entries: pl.DataFrame, codes: pl.DataFrame
) -> None:
    table = build_index_defaults(entries, codes, held_out={"appendicitis"})
    assert "appendicitis" not in set(table["key"])
    assert "acute appendicitis" in set(table["key"])


@pytest.fixture()
def wrapped(
    tmp_path: Path, entries: pl.DataFrame, codes: pl.DataFrame
) -> DefaultFirstRetriever:
    csv = tmp_path / "codes.csv"
    codes.with_columns(
        category_code=pl.col(CODE_COLUMN).str.slice(0, 3), chapter=pl.lit("1")
    ).write_csv(csv)
    kb = KnowledgeBase(csv)
    return DefaultFirstRetriever(
        Bm25Retriever(kb),
        kb,
        build_index_defaults(entries, codes),
        build_index_words(entries),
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


def test_index_words_hold_terms_that_point_elsewhere_and_word_forms(
    entries: pl.DataFrame,
) -> None:
    rows = set(build_index_words(entries).iter_rows())
    assert ("ache", "pain", "term") in rows
    assert ("tumor", term_key("neoplasm unspecified behavior"), "term") in rows
    assert ("testicular", "testis", "form") in rows
    # "cervical" can be the neck, so it is never read as the cervix
    assert not [row for row in rows if "cervical" in row[:2]]


@pytest.mark.parametrize(
    ("query", "code"),
    [
        ("muscle ache", "M7910"),  # "Ache see Pain"
        ("brain tumor", "D496"),  # "Tumor see Neoplasm, unspecified behavior"
        ("testicular torsion", "N4400"),
        ("sprained wrist", "S63509A"),  # a main term's participle
        ("collarbone fracture", "S42009A"),  # one word in two
        ("bed wetting", "R32"),  # two words in one
    ],
)
def test_a_query_is_reworded_as_the_index_does(
    wrapped: DefaultFirstRetriever, query: str, code: str
) -> None:
    assert wrapped.search(query, top_k=1)[0].code == code


def test_rewording_never_just_drops_a_word(wrapped: DefaultFirstRetriever) -> None:
    # "Urgency, hypertensive see Hypertension" would lose the urgency
    assert wrapped.search("hypertensive urgency", top_k=1)[0].code == "I160"


def test_a_long_query_is_not_reworded(wrapped: DefaultFirstRetriever) -> None:
    query = "bed wetting one two three four five six seven"
    assert wrapped.default_for(query) is None


def test_an_index_default_is_always_a_good_match(
    wrapped: DefaultFirstRetriever,
) -> None:
    top = wrapped.search("muscle ache", top_k=1)[0]  # "Myalgia" shares no word with it
    assert wrapped.is_good_match("muscle ache", top)
    other = wrapped.search("streptococcal nonsense words", top_k=1)[0]
    assert not wrapped.is_good_match("streptococcal nonsense words", other)
