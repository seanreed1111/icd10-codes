"""Family-history codes from the tabular list's "Conditions classifiable to" notes."""

from pathlib import Path

import polars as pl
import pytest

from icd10_codes.cdc_files import CODE_COLUMN
from icd10_codes.family_history import build_family_history, split_family_history
from icd10_codes.index_cache import load_retriever
from icd10_codes.retriever import Retriever
from icd10_codes.settings import Settings


@pytest.mark.parametrize(
    ("query", "condition"),
    [
        ("family history of gout", "gout"),
        ("Gout, family history", "Gout"),
        ("family medical history of gout", "gout"),
        ("family hx of gout", "gout"),
        ("fhx gout", "gout"),
        ("FH of gout", "gout"),
        ("family history", None),
        ("no family history of gout", None),
        ("history of gout", None),
        ("familial hypercholesterolemia", None),
    ],
)
def test_split_family_history(query: str, condition: str | None) -> None:
    assert split_family_history(query) == condition


TABULAR_XML = """<ICD10CM.tabular><chapter><name>21</name><desc>Factors</desc>
  <section id="Z80-Z84"><desc>Family history</desc>
    {diags}
  </section></chapter></ICD10CM.tabular>
"""
NOTES = {
    "Z80.4": "Conditions classifiable to C51-C63",
    "Z80.8": "Conditions classifiable to C69-C79",
    "Z81.1": "Conditions classifiable to F10.-",
    "Z81.8": "Conditions classifiable elsewhere in F01-F99",
    "Z82.3": "Conditions classifiable to I60-I64",
    "Z85.3": "Conditions classifiable to C50.-",  # personal history
}
CODES = {
    "C569": "Malignant neoplasm of unspecified ovary",
    "C519": "Malignant neoplasm of vulva, unspecified",
    "C7A00": "Malignant carcinoid tumor of unspecified site",
    "C509": "Malignant neoplasm of breast",
    "F1020": "Alcohol dependence, uncomplicated",
    "F209": "Schizophrenia, unspecified",
    "I639": "Cerebral infarction, unspecified",
    "I679": "Cerebrovascular disease, unspecified",
    "Z8041": "Family history of malignant neoplasm of ovary",
    "Z8042": "Family history of malignant neoplasm of prostate",
    "Z8049": "Family history of malignant neoplasm of other genital organs",
    "Z808": "Family history of malignant neoplasm of other organs or systems",
    "Z811": "Family history of alcohol abuse and dependence",
    "Z818": "Family history of other mental and behavioral disorders",
    "Z823": "Family history of stroke",
}
# In the tabular list's order, where C7A comes between C75 and C76.
CATEGORIES = "C50 C51 C56 C63 C69 C75 C7A C76 C79 F01 F10 F20 F99 I60 I63 I67".split()


def test_build_family_history(tmp_path: Path) -> None:
    tabular = tmp_path / "tabular.xml"
    diags = "".join(
        f"<diag><name>{code}</name><desc>x</desc>"
        f"<inclusionTerm><note>{note}</note></inclusionTerm></diag>"
        for code, note in NOTES.items()
    )
    tabular.write_text(TABULAR_XML.format(diags=diags))
    table = build_family_history(
        tabular,
        pl.DataFrame({CODE_COLUMN: list(CODES), "description": list(CODES.values())}),
        pl.DataFrame({CODE_COLUMN: CATEGORIES, "description": [""] * len(CATEGORIES)}),
    )
    assert dict(table.iter_rows()) == {
        "C569": "Z8041",  # its description names the ovary
        "C519": "Z8049",  # no code for the vulva, so "other genital organs"
        "C7A00": "Z808",  # inside C69-C79 in tabular order
        "F1020": "Z811",  # the narrower of two ranges
        "F209": "Z818",
        "I639": "Z823",  # I64 is gone, so the range ends at I63
    }


@pytest.fixture(scope="module", params=[False, True], ids=["bm25", "tfidf"])
def release_retriever(request: pytest.FixtureRequest) -> Retriever:
    return load_retriever(Settings(_env_file=None, search_uses_tfidf=request.param))


@pytest.mark.parametrize(
    ("query", "code"),
    [
        ("family history of diabetes", "Z833"),  # the Index has this one
        ("family history of heart attack", "Z8249"),
        ("family history of hypertension", "Z8249"),
        ("high blood pressure, family history", "Z8249"),
        ("family history of ovarian cancer", "Z8041"),
        ("family history of colon cancer", "Z800"),
        ("family history of depression", "Z818"),
        ("family history of psoriasis", "Z840"),
        ("family history of preeclampsia", "Z8489"),  # no range covers pregnancy
    ],
)
def test_family_history_searches(
    release_retriever: Retriever, query: str, code: str
) -> None:
    results = release_retriever.search(query, top_k=3)
    assert results[0].code == code
    assert [r.rank for r in results] == [1, 2, 3]
    assert release_retriever.search_with_siblings(query, top_k=1)[0].code == code


def test_a_negated_family_history_is_not_treated_as_one(
    release_retriever: Retriever,
) -> None:
    first = release_retriever.search("no family history of hypertension", top_k=1)[0]
    assert not first.matched_text.startswith("family history of ")
