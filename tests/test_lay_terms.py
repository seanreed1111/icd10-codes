"""Everyday words and abbreviations rewritten into the code set's words."""

from pathlib import Path

import pytest

from icd10_codes.lay_terms import LAY_TERMS, LayTermRetriever, rewrite_lay_terms
from icd10_codes.retriever import Retriever, SearchResult, SearchResultWithSiblings


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("COPD", "chronic obstructive pulmonary disease"),
        ("gallstones", "cholelithiasis"),
        ("Strep throat", "streptococcal pharyngitis"),
        ("stomach flu", "intestinal flu"),  # the longer phrase wins over "flu"
        ("the flu", "the influenza"),
        ("broken wrist", "fracture wrist"),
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
    ],
)
def test_rewrite_leaves_other_words_alone(query: str) -> None:
    assert rewrite_lay_terms(query) == query


def test_list_keys_are_lower_case_and_differ_from_their_rewrite() -> None:
    for key, value in LAY_TERMS.items():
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
    assert inner.queries == ["chronic obstructive pulmonary disease"] * 2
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
    ],
)
def test_bm25_cancers_come_before_secondary_and_history_codes(
    query: str, code: str
) -> None:
    from icd10_codes.index_cache import load_retriever
    from icd10_codes.settings import Settings

    retriever = load_retriever(Settings(search_uses_tfidf=False))
    assert retriever.search(query, top_k=1)[0].code == code
