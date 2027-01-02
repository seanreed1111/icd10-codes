"""Tests for TfidfRetriever search methods."""

import json
from pathlib import Path

import polars as pl
import pytest

from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.retriever import (
    Bm25Retriever,
    SearchResult,
    SearchResultWithSiblings,
    TfidfRetriever,
    TypoCorrector,
    WordWeights,
    content_words,
    hyphenated_spellings,
    singular,
    words_needed,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_ROWS = [
    ("A000", "Cholera due to Vibrio cholerae 01, biovar cholerae", "A00", 1),
    ("A001", "Cholera due to Vibrio cholerae 01, biovar eltor", "A00", 1),
    ("A009", "Cholera, unspecified", "A00", 1),
    ("A0100", "Typhoid fever, unspecified", "A01", 1),
    ("B0000", "Eczema herpeticum", "B00", 1),
    ("E1110", "Type 2 diabetes mellitus with ketoacidosis without coma", "E11", 4),
    ("E1165", "Type 2 diabetes mellitus with hyperglycemia", "E11", 4),
    (
        "I2510",
        "Atherosclerotic heart disease of native coronary artery without angina pectoris",
        "I25",
        9,
    ),
    ("J449", "Chronic obstructive pulmonary disease, unspecified", "J44", 10),
]


@pytest.fixture()
def sample_csv(tmp_path: Path) -> Path:
    """Write a minimal enriched CSV that KnowledgeBase can parse."""
    csv_path = tmp_path / "sample.csv"
    pl.DataFrame(
        {
            "ICD10-CM-CODE": [r[0] for r in SAMPLE_ROWS],
            "description": [r[1] for r in SAMPLE_ROWS],
            "category_code": [r[2] for r in SAMPLE_ROWS],
            "chapter": [r[3] for r in SAMPLE_ROWS],
        }
    ).write_csv(csv_path)
    return csv_path


@pytest.fixture()
def kb(sample_csv: Path) -> KnowledgeBase:
    return KnowledgeBase(sample_csv)


@pytest.fixture(params=[TfidfRetriever, Bm25Retriever], ids=["tfidf", "bm25"])
def retriever(kb: KnowledgeBase, request: pytest.FixtureRequest) -> TfidfRetriever:
    return request.param(kb)


# ---------------------------------------------------------------------------
# search() tests
# ---------------------------------------------------------------------------


class TestSearch:
    def test_returns_list_of_search_result(self, retriever: TfidfRetriever) -> None:
        results = retriever.search("cholera")
        assert isinstance(results, list)
        assert all(isinstance(r, SearchResult) for r in results)

    def test_top_result_is_most_relevant(self, retriever: TfidfRetriever) -> None:
        results = retriever.search("cholera")
        assert len(results) > 0
        assert results[0].rank == 1
        # All cholera codes should be in the top results
        result_codes = {r.code for r in results}
        assert (
            "A000" in result_codes or "A001" in result_codes or "A009" in result_codes
        )

    def test_scores_are_descending(self, retriever: TfidfRetriever) -> None:
        results = retriever.search("cholera")
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_ranks_are_sequential(self, retriever: TfidfRetriever) -> None:
        results = retriever.search("cholera")
        ranks = [r.rank for r in results]
        assert ranks == list(range(1, len(ranks) + 1))

    def test_zero_score_results_excluded(self, retriever: TfidfRetriever) -> None:
        results = retriever.search("cholera")
        assert all(r.score > 0 for r in results)

    def test_top_k_limits_results(self, retriever: TfidfRetriever) -> None:
        results = retriever.search("disease", top_k=2)
        assert len(results) <= 2

    def test_no_match_returns_empty(self, retriever: TfidfRetriever) -> None:
        results = retriever.search("xyznonexistentterm")
        assert results == []

    def test_empty_query_returns_empty(self, retriever: TfidfRetriever) -> None:
        results = retriever.search("")
        assert results == []

    def test_top_k_zero_returns_empty(self, retriever: TfidfRetriever) -> None:
        results = retriever.search("cholera", top_k=0)
        assert results == []

    def test_top_k_larger_than_corpus_returns_at_most_corpus_size(
        self, retriever: TfidfRetriever
    ) -> None:
        results = retriever.search("disease", top_k=100_000)
        assert len(results) <= len(SAMPLE_ROWS)

    def test_diabetes_query(self, retriever: TfidfRetriever) -> None:
        results = retriever.search("diabetes")
        result_codes = {r.code for r in results}
        assert "E1110" in result_codes or "E1165" in result_codes

    def test_pulmonary_disease_query(self, retriever: TfidfRetriever) -> None:
        results = retriever.search("pulmonary disease")
        assert results[0].code == "J449"


# ---------------------------------------------------------------------------
# search_with_siblings() tests
# ---------------------------------------------------------------------------


class TestSearchWithSiblings:
    def test_returns_search_result_with_siblings(
        self, retriever: TfidfRetriever
    ) -> None:
        results = retriever.search_with_siblings("cholera")
        assert isinstance(results, list)
        assert all(isinstance(r, SearchResultWithSiblings) for r in results)

    def test_siblings_share_category_prefix(self, retriever: TfidfRetriever) -> None:
        results = retriever.search_with_siblings("cholera")
        for r in results:
            assert r.category_code == r.code[:3]
            for sib in r.siblings:
                assert sib["code"][:3] == r.category_code

    def test_cholera_has_three_siblings(self, retriever: TfidfRetriever) -> None:
        results = retriever.search_with_siblings("cholera")
        # Find the result with category A00
        a00_results = [r for r in results if r.category_code == "A00"]
        assert len(a00_results) > 0
        # A00 category has 3 codes in our sample data
        assert len(a00_results[0].siblings) == 3

    def test_siblings_contain_code_and_description(
        self, retriever: TfidfRetriever
    ) -> None:
        results = retriever.search_with_siblings("cholera")
        for r in results:
            for sib in r.siblings:
                assert "code" in sib
                assert "description" in sib

    def test_scores_match_basic_search(self, retriever: TfidfRetriever) -> None:
        basic = retriever.search("diabetes", top_k=3)
        enriched = retriever.search_with_siblings("diabetes", top_k=3)
        assert len(basic) == len(enriched)
        for b, e in zip(basic, enriched, strict=True):
            assert b.code == e.code
            assert b.score == e.score


# ---------------------------------------------------------------------------
# Integration test against test_v1.json (uses full KB)
# ---------------------------------------------------------------------------


@pytest.fixture(
    scope="module", params=[TfidfRetriever, Bm25Retriever], ids=["tfidf", "bm25"]
)
def full_retriever(request: pytest.FixtureRequest) -> TfidfRetriever:
    """Build each retriever from the real processed data (slow, once per module)."""
    kb = KnowledgeBase()  # the release Settings picks (ICD10_RELEASE, default 2027)
    return request.param(kb)


@pytest.fixture()
def test_cases() -> list[dict[str, str]]:
    path = Path(__file__).parent / "data" / "test_v1.json"
    return json.loads(path.read_text())


@pytest.mark.parametrize("idx", range(20), ids=[f"case-{i}" for i in range(20)])
def test_v1_expected_code_in_top_10(
    full_retriever: TfidfRetriever,
    test_cases: list[dict[str, str]],
    idx: int,
) -> None:
    """The expected code should appear somewhere in the top 10 results."""
    case = test_cases[idx]
    results = full_retriever.search(case["description"], top_k=10)
    result_codes = {r.code for r in results}
    assert case["expected_code"] in result_codes, (
        f"Expected {case['expected_code']} for '{case['description']}' "
        f"but got {[r.code for r in results[:5]]}"
    )


# ---------------------------------------------------------------------------
# Aliases
# ---------------------------------------------------------------------------


@pytest.fixture()
def alias_retriever(tmp_path: Path) -> TfidfRetriever:
    path = tmp_path / "aliases.parquet"
    pl.DataFrame(
        {
            "ICD10-CM-CODE": ["I10", "I110", "R0602"],
            "description": [
                "Essential (primary) hypertension",
                "Hypertensive heart disease with heart failure",
                "Shortness of breath",
            ],
            "description_aliases": [["high blood pressure"], [], []],
            "category_code": ["I10", "I11", "R06"],
            "chapter": [9, 9, 18],
        }
    ).write_parquet(path)
    return TfidfRetriever(KnowledgeBase(path))


def test_alias_finds_a_code_its_description_never_mentions(
    alias_retriever: TfidfRetriever,
) -> None:
    results = alias_retriever.search("high blood pressure", top_k=3)
    assert results[0].code == "I10"
    assert results[0].matched_text == "high blood pressure"


def test_matched_text_is_the_description_when_it_matches_best(
    alias_retriever: TfidfRetriever,
) -> None:
    results = alias_retriever.search("shortness of breath", top_k=1)
    assert results[0].code == "R0602"
    assert results[0].matched_text == "Shortness of breath"


def test_a_code_is_listed_once_however_many_texts_match(tmp_path: Path) -> None:
    path = tmp_path / "dupes.parquet"
    pl.DataFrame(
        {
            "ICD10-CM-CODE": ["J45909", "J449"],
            "description": [
                "Unspecified asthma, uncomplicated",
                "Chronic obstructive pulmonary disease",
            ],
            "description_aliases": [["asthma NOS", "asthma, childhood"], []],
            "category_code": ["J45", "J44"],
            "chapter": [10, 10],
        }
    ).write_parquet(path)
    codes = [
        r.code for r in TfidfRetriever(KnowledgeBase(path)).search("asthma", top_k=5)
    ]
    assert codes == ["J45909"]


# ---------------------------------------------------------------------------
# Typo correction, saving and loading, with/without
# ---------------------------------------------------------------------------


def test_typo_corrector_fixes_one_edit_and_leaves_the_rest() -> None:
    fixer = TypoCorrector(
        {"hypertension", "streptococcal", "fibroid", "cholera"}, {"back"}
    )
    assert fixer.correct("hyperetnsion") == "hypertension"  # two letters swapped
    assert fixer.correct("fibroids") == "fibroid"
    assert fixer.correct("strep throat") == "strep throat"  # starts an index word
    assert fixer.correct("back pain") == "back pain"  # stop word; "pain" is too short
    assert fixer.correct("xylophone") == "xylophone"  # nothing one edit away


def test_a_plural_in_ies_becomes_its_singular() -> None:
    fixer = TypoCorrector({"allergy", "series"})
    assert fixer.correct("allergies") == "allergy"
    assert fixer.correct("series") == "series"  # already an index word


def test_correct_words_are_never_corrected(kb: KnowledgeBase) -> None:
    assert Bm25Retriever(kb).correct_query("cholero") == "cholera"
    known = Bm25Retriever(kb, correct_words=frozenset({"cholero"}))
    assert known.correct_query("cholero") == "cholero"


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("gallstones", "gallstone"),
        ("cavities", "cavity"),
        ("eyes", "eye"),
        ("calculus", "calculus"),
        ("gas", "gas"),
    ],
)
def test_singular(word: str, expected: str) -> None:
    assert singular(word) == expected


def test_share_matched_weighs_rare_words_more() -> None:
    weights = WordWeights({"bite": 900.0, "spider": 9.0}, texts=1000)
    bite = SearchResult(1, "W540XXA", "Bitten by dog", 1.0, "Bite, dog")
    spider = SearchResult(1, "I781", "Nevus, non-neoplastic", 1.0, "Spider nevus")
    assert weights.share_matched("spider bite", bite) < 0.3
    assert weights.share_matched("spider bite", spider) > 0.7
    assert weights.share_matched("dogs", bite) == 1.0  # singular or plural
    assert weights.share_matched("dog zzz", bite) == 0.5  # neither is in the index
    assert weights.share_matched("the", bite) == 0.0


def test_is_good_match_needs_more_than_a_stray_word(retriever: TfidfRetriever) -> None:
    for query, good in (("typhoid fever", True), ("typhoid xylophone lesson", False)):
        assert retriever.is_good_match(query, retriever.search(query, 1)[0]) == good


def test_a_word_the_index_hyphenates_gets_its_hyphen() -> None:
    hyphenated = hyphenated_spellings(
        ["Severe Pre-eclampsia", "X-ray", "Non-Q-wave", "Hour-glass stomach"]
    )
    assert hyphenated == {"preeclampsia": "pre-eclampsia", "hourglass": "hour-glass"}
    fixer = TypoCorrector(
        {"pre", "eclampsia", "severe", "hourglass"}, hyphenated=hyphenated
    )
    assert fixer.correct("severe preeclampsia") == "severe pre-eclampsia"
    assert fixer.correct("pre-eclampsia") == "pre-eclampsia"
    assert fixer.correct("hourglass") == "hourglass"  # already an index word


def test_typo_correction_finds_the_code(retriever: TfidfRetriever) -> None:
    results = retriever.search("cholrea unspecified", top_k=1)
    assert results[0].code == "A009"


@pytest.mark.parametrize("cls", [TfidfRetriever, Bm25Retriever], ids=["tfidf", "bm25"])
def test_saved_index_loads_back_with_the_same_results(
    kb: KnowledgeBase, tmp_path: Path, cls: type[TfidfRetriever] | type[Bm25Retriever]
) -> None:
    built = cls(kb)
    built.save(tmp_path / cls.name)
    loaded = cls.load(tmp_path / cls.name, kb)
    for query in ["cholera", "type 2 diabetes hyperglycemia", "heart disease"]:
        assert loaded.search(query, top_k=5) == built.search(query, top_k=5)
    assert not list((tmp_path / cls.name).glob("*.pkl"))


def test_bm25_tells_with_from_without(tmp_path: Path) -> None:
    path = tmp_path / "ascites.parquet"
    pl.DataFrame(
        {
            "ICD10-CM-CODE": ["K7030", "K7031"],
            "description": [
                "Alcoholic cirrhosis of liver without ascites",
                "Alcoholic cirrhosis of liver with ascites",
            ],
            "description_aliases": [[], []],
            "category_code": ["K70", "K70"],
            "chapter": [11, 11],
        }
    ).write_parquet(path)
    bm25 = Bm25Retriever(KnowledgeBase(path))
    assert bm25.search("alcoholic cirrhosis with ascites", top_k=1)[0].code == "K7031"
    assert (
        bm25.search("alcoholic cirrhosis without ascites", top_k=1)[0].code == "K7030"
    )


# ---------------------------------------------------------------------------
# General code first, typo tie-breaks
# ---------------------------------------------------------------------------


@pytest.fixture()
def asthma_kb(tmp_path: Path) -> KnowledgeBase:
    path = tmp_path / "asthma.parquet"
    pl.DataFrame(
        {
            "ICD10-CM-CODE": ["J45998", "J45909", "J4540"],
            "description": [
                "Other asthma",
                "Unspecified asthma, uncomplicated",
                "Moderate persistent asthma, uncomplicated",
            ],
            # The same alias on every code, as a category-level inclusion term gives.
            "description_aliases": [["asthma"], ["asthma"], ["asthma"]],
            "category_code": ["J45", "J45", "J45"],
            "chapter": [10, 10, 10],
        }
    ).write_parquet(path)
    return KnowledgeBase(path)


@pytest.mark.parametrize("cls", [TfidfRetriever, Bm25Retriever], ids=["tfidf", "bm25"])
def test_a_bare_phrase_finds_the_unspecified_code_first(
    asthma_kb: KnowledgeBase, cls: type[TfidfRetriever] | type[Bm25Retriever]
) -> None:
    assert cls(asthma_kb).search("asthma", top_k=1)[0].code == "J45909"


@pytest.mark.parametrize("cls", [TfidfRetriever, Bm25Retriever], ids=["tfidf", "bm25"])
def test_a_detailed_phrase_still_finds_the_specific_code(
    asthma_kb: KnowledgeBase, cls: type[TfidfRetriever] | type[Bm25Retriever]
) -> None:
    results = cls(asthma_kb).search("moderate persistent asthma", top_k=1)
    assert results[0].code == "J4540"


def test_content_words_drops_stop_words() -> None:
    assert content_words("Asthma, with the 2 NOS") == frozenset({"asthma", "2", "nos"})


def test_typo_tie_prefers_swapped_letters_then_common_words() -> None:
    fixer = TypoCorrector(
        {"throat", "thorax", "cough", "couch"}, frequency={"couch": 1.0}
    )
    assert fixer.correct("strep thorat") == "strep throat"  # same letters as "thorat"
    assert fixer.correct("coughh") == "cough"  # one letter dropped
    assert fixer.corrections("strep thorat") == [("thorat", "throat")]


def test_correct_query_shows_what_the_search_runs(retriever: TfidfRetriever) -> None:
    assert retriever.correct_query("cholrea") == "cholera"
    assert retriever.correct_query("cholera") == "cholera"


# ---------------------------------------------------------------------------
# Context rules: pregnancy, newborn and later-encounter codes; with/without
# ---------------------------------------------------------------------------


def test_split_negated_reads_without_lists() -> None:
    from icd10_codes.retriever import split_negated

    positive, negated = split_negated(
        "Calculus of bile duct without cholangitis or cholecystitis with obstruction"
    )
    assert negated == {"cholangitis", "cholecystitis"}
    assert {"calculus", "bile", "duct", "obstruction"} <= positive


CONTEXT_ROWS = [
    ("N390", "Urinary tract infection, site not specified", "N39", "14"),
    ("P393", "Neonatal urinary tract infection", "P39", "16"),
    ("O8620", "Urinary tract infection following delivery, unspecified", "O86", "15"),
    (
        "S72001A",
        "Fracture of unspecified part of neck of right femur, initial encounter",
        "S72",
        "19",
    ),
    (
        "S72001S",
        "Fracture of unspecified part of neck of right femur, sequela",
        "S72",
        "19",
    ),
    (
        "K8010",
        "Calculus of gallbladder with chronic cholecystitis without obstruction",
        "K80",
        "11",
    ),
    (
        "K8020",
        "Calculus of gallbladder without cholecystitis without obstruction",
        "K80",
        "11",
    ),
]


@pytest.fixture()
def context_retriever(tmp_path: Path) -> Bm25Retriever:
    # BM25 only: on seven codes, TF-IDF's cosine favours the shortest description more
    # than on the full code set, where the end-to-end tests in test_lay_terms.py check it.
    path = tmp_path / "context.csv"
    pl.DataFrame(
        CONTEXT_ROWS,
        schema=["ICD10-CM-CODE", "description", "category_code", "chapter"],
        orient="row",
    ).write_csv(path)
    return Bm25Retriever(KnowledgeBase(path))


def test_pregnancy_and_newborn_codes_need_a_word_that_says_so(
    context_retriever: Bm25Retriever,
) -> None:
    assert context_retriever.search("urinary tract infection", 1)[0].code == "N390"
    assert (
        context_retriever.search("neonatal urinary tract infection", 1)[0].code
        == "P393"
    )
    found = context_retriever.search("urinary tract infection after delivery", 1)
    assert found[0].code == "O8620"


def test_later_encounter_codes_need_a_word_that_says_so(
    context_retriever: Bm25Retriever,
) -> None:
    assert context_retriever.search("fracture neck of femur", 1)[0].code == "S72001A"
    found = context_retriever.search("fracture neck of femur sequela", 1)
    assert found[0].code == "S72001S"


def test_a_description_that_says_without_a_query_word_goes_later(
    context_retriever: Bm25Retriever,
) -> None:
    assert (
        context_retriever.search("calculus of gallbladder with cholecystitis", 1)[
            0
        ].code
        == "K8010"
    )
    found = context_retriever.search("calculus of gallbladder without cholecystitis", 1)
    assert found[0].code == "K8020"


@pytest.mark.parametrize(
    ("description", "word"),
    [
        ("Leukemia, unspecified, in remission", "remission"),
        ("Toxic effect of venom of bees, assault, initial encounter", "assault"),
        ("Poisoning by heroin, intentional self-harm, initial encounter", "suicide"),
        ("Poisoning by heroin, undetermined, initial encounter", "undetermined"),
        ("Family history of leukemia", "family"),
    ],
)
def test_details_a_query_must_ask_for(description: str, word: str) -> None:
    assert [word in words for words in words_needed(description)] == [True]


def test_a_usual_code_needs_no_extra_word() -> None:
    assert words_needed("Leukemia, unspecified not having achieved remission") == []
    assert words_needed("Poisoning by heroin, accidental (unintentional)") == []
