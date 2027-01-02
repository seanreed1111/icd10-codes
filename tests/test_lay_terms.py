"""Everyday words and abbreviations rewritten into the code set's words."""

from pathlib import Path

import pytest

from icd10_codes.lay_terms import (
    EVERYDAY_WORDS,
    LAY_TERMS,
    WHOLE_QUERY_TERMS,
    LayTermRetriever,
    rewrite_lay_terms,
)
from icd10_codes.retriever import (
    Match,
    Retriever,
    SearchResult,
    SearchResultWithSiblings,
)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("COPD", "chronic obstructive pulmonary disease"),
        ("gallstones", "cholelithiasis"),
        ("Strep throat", "streptococcal pharyngitis"),
        ("stomach flu", "intestinal flu"),  # the longer phrase wins over "flu"
        ("the flu", "the influenza"),
        ("broken wrist", "fracture wrist"),
        ("Smoking", "nicotine dependence"),
        ("opioid overdose", "opioid poisoning"),
        ("cavity", "dental caries"),
        ("knee hurts", "knee pain"),
    ],
)
def test_rewrite_replaces_listed_words(query: str, expected: str) -> None:
    assert rewrite_lay_terms(query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "influenza",  # "flu" only as a whole word
        "monolithic",  # "mono" only as a whole word
        "copd-like",  # hyphenated words are left alone
        "athlete's heart",
        "chronic kidney disease",  # already medical
        "passive smoking",  # "smoking" only as the whole query
        "smoking during pregnancy",
        "nasal cavity polyp",
    ],
)
def test_rewrite_leaves_other_words_alone(query: str) -> None:
    assert rewrite_lay_terms(query) == query


def test_list_keys_are_lower_case_and_differ_from_their_rewrite() -> None:
    for key, value in (*LAY_TERMS.items(), *WHOLE_QUERY_TERMS.items()):
        assert key == key.lower()
        assert key != value.lower()


def test_a_rewrite_is_never_itself_a_listed_word() -> None:
    assert not set(LAY_TERMS.values()) & set(LAY_TERMS)


def test_the_rewrite_runs_once() -> None:
    # "intestinal flu" holds "flu", but the rewrite is a single pass
    assert rewrite_lay_terms(rewrite_lay_terms("stomach flu")) == "intestinal influenza"
    assert rewrite_lay_terms("stomach flu") == "intestinal flu"


class FakeRetriever:
    name = "bm25"

    def __init__(self) -> None:
        self.queries: list[str] = []

    def correct_query(self, query: str) -> str:
        return query.replace("stmoach", "stomach")

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        return [SearchResult(1, "J449", "COPD", 1.0, query)][:top_k]

    def search_with_siblings(
        self, query: str, top_k: int = 5
    ) -> list[SearchResultWithSiblings]:
        self.queries.append(query)
        return []

    def is_good_match(self, query: str, top: Match) -> bool:
        self.queries.append(query)
        return True

    def save(self, directory: Path) -> None:
        raise NotImplementedError


def test_typos_are_fixed_before_the_rewrite() -> None:
    wrapped = LayTermRetriever(FakeRetriever())
    assert wrapped.correct_query("stmoach flu") == "intestinal flu"


def test_search_sends_the_rewritten_query() -> None:
    inner = FakeRetriever()
    wrapped = LayTermRetriever(inner)
    wrapped.search("copd", top_k=1)
    wrapped.search_with_siblings("copd", top_k=1)
    wrapped.is_good_match("copd", SearchResult(1, "J449", "COPD", 1.0, "COPD"))
    assert inner.queries == ["chronic obstructive pulmonary disease"] * 3
    assert wrapped.name == "bm25"


@pytest.fixture(scope="module", params=[False, True], ids=["bm25", "tfidf"])
def release_retriever(request: pytest.FixtureRequest) -> Retriever:
    from icd10_codes.index_cache import load_retriever
    from icd10_codes.settings import Settings

    return load_retriever(Settings(search_uses_tfidf=request.param))


@pytest.mark.parametrize(
    ("query", "code"),
    [
        ("copd", "J449"),
        ("gallstones", "K8020"),
        ("strep throat", "J020"),
        ("sore throat", "J029"),
        # pregnancy and newborn codes need a word that says so
        ("uti", "N390"),
        ("dvt", "I82409"),
        # "without cholecystitis" contradicts the query
        ("gallstones with cholecystitis", "K8010"),
        # the initial encounter comes before a sequela
        ("broken wrist", "S62109A"),
        # the seven that missed after the list was added, except "labor pain"
        ("heart attack", "I219"),
        ("broken hip", "S72009A"),
        ("flat feet", "M2140"),
        ("bedsore", "L8990"),
        ("preeclampsia", "O1490"),
        ("morning sickness", "O210"),
        ("skin cancer", "C4490"),
        ("metastatic cancer", "C799"),
        # the ones that still missed after that, except "labor pain"
        ("cervical cancer", "C539"),
        ("throat cancer", "C140"),
        ("testicular cancer", "C6290"),
        ("brain tumor", "D496"),
        ("lower back pain", "M5450"),
        ("stomach ache", "R109"),
        ("smoking", "F17200"),
        ("ingrown toenail", "L600"),
        ("mouth ulcer", "K121"),
        ("torn acl", "S83519A"),
        ("opioid overdose", "T402X1A"),
        ("bee sting", "T63441A"),
        ("dog bite", "W540XXA"),
        ("leukemia", "C9590"),
        ("snapping knee", "M238X9"),
        # the last round
        ("spider bite", "T63391A"),
        ("wasp sting", "T63461A"),
        ("snake bite", "T63001A"),
        ("mosquito bite", "W57XXXA"),
        ("tick bite", "W57XXXA"),
        ("dry eyes", "H04129"),
        ("tylenol overdose", "T391X1A"),
        ("low testosterone", "E291"),
        ("cavity", "K029"),
        ("ringing in ears", "H9319"),
        ("sprained wrist", "S63509A"),
        ("dislocated shoulder", "S43006A"),
        ("broken collarbone", "S42009A"),
        ("blood clot in leg", "I82409"),
        ("blood clot in lung", "I2699"),
        ("swollen lymph nodes", "R599"),
        ("cold sore", "B001"),
        ("quit smoking", "Z716"),
        ("earache", "H9209"),
        ("hammertoe", "M2040"),
        ("bed wetting", "R32"),
        ("allergies", "T7840XA"),
        ("irregular heartbeat", "I499"),
        # right before, and close to the ones above
        ("lung cancer", "C3490"),
        ("breast cancer", "C50919"),
        ("food poisoning", "A059"),
        ("passive smoking", "Z7722"),
        ("smoking during pregnancy", "O99330"),
    ],
)
def test_everyday_terms_find_their_code_first(
    release_retriever: Retriever, query: str, code: str
) -> None:
    assert release_retriever.search(query, top_k=1)[0].code == code


@pytest.mark.parametrize(
    ("query", "code"),
    [
        # a secondary cancer, or a history of one, needs a word that says so
        ("kidney cancer", "C649"),  # not Z80.51, family history of it
        ("history of breast cancer", "Z853"),
        ("uti in pregnancy", "O2341"),
    ],
)
def test_bm25_cancers_come_before_secondary_and_history_codes(
    query: str, code: str
) -> None:
    from icd10_codes.index_cache import load_retriever
    from icd10_codes.settings import Settings

    retriever = load_retriever(Settings(search_uses_tfidf=False))
    assert retriever.search(query, top_k=1)[0].code == code


def test_typo_correction_leaves_listed_words_alone(
    release_retriever: Retriever,
) -> None:
    for phrase, medical in (LAY_TERMS | WHOLE_QUERY_TERMS).items():
        assert release_retriever.correct_query(phrase) == medical
    assert {"hurts", "tylenol"} <= EVERYDAY_WORDS


@pytest.mark.parametrize(
    ("query", "is_good"),
    [
        ("spider bite", True),
        ("type 2 diabetes with hyperglycemia", True),
        ("copd", True),
        ("family history of hypertension", True),
        ("dizzy", True),  # "dizziness"
        # only a stray word fits
        ("broken heart emoji", False),
        ("concert tickets", False),
        ("family history of concert tickets", False),
        ("spider plant watering", False),
    ],
)
def test_good_match(release_retriever: Retriever, query: str, is_good: bool) -> None:
    found = release_retriever.search(query, top_k=1)
    assert (bool(found) and release_retriever.is_good_match(query, found[0])) == is_good
