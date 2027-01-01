"""Note-coding evaluation: chunking, prediction and scoring."""

import zipfile
from pathlib import Path

import pytest

from icd10_codes.note_eval import (
    PredictConfig,
    chunk_note,
    gold_breakdown,
    grid,
    load_gold,
    load_split,
    normalize_code,
    predict,
    score,
    search_notes,
    tune,
    unpack_codiesp,
)
from icd10_codes.retriever import SearchResult

BILLABLE = frozenset({"I10", "N390", "R519", "M5450", "W19XXXA", "E119"})


def test_normalize_code_drops_dots_and_upper_cases() -> None:
    assert normalize_code("n39.0") == "N390"
    assert normalize_code("w19.xxxa") == "W19XXXA"


def test_load_gold_reads_note_and_code(tmp_path: Path) -> None:
    tsv = tmp_path / "devD.tsv"
    tsv.write_text("a\ti10\na\tn39.0\nb\tr51\na\ti10\n\n", encoding="utf-8")
    assert load_gold(tsv) == {"a": {"I10", "N390"}, "b": {"R51"}}


def test_load_split_keeps_notes_with_english_text(tmp_path: Path) -> None:
    split = tmp_path / "dev"
    (split / "text_files_en").mkdir(parents=True)
    (split / "devD.tsv").write_text("b\ti10\na\tr51\nc\te11.9\n", encoding="utf-8")
    for note in ("a", "b"):
        (split / "text_files_en" / f"{note}.txt").write_text("x", encoding="utf-8")
    ids, gold = load_split(tmp_path, "dev")
    assert ids == ["a", "b"]
    assert gold == {"a": {"R51"}, "b": {"I10"}}


def test_chunk_note_makes_overlapping_windows_and_the_whole_note() -> None:
    text = "One two three. Four five six. Seven eight nine. Ten eleven twelve."
    chunks = chunk_note(text, window=2)
    assert chunks == [
        "One two three. Four five six.",
        "Four five six. Seven eight nine.",
        "Seven eight nine. Ten eleven twelve.",
        text,
    ]


def test_chunk_note_drops_short_sentences() -> None:
    chunks = chunk_note("Hi. One two three.", window=1)
    assert chunks == ["One two three.", "Hi. One two three."]


HITS = [
    [("I10", 12.0), ("E119", 6.0), ("N390", 4.0)],
    [("I10", 9.0), ("N390", 8.0)],
    [("R519", 5.0)],
]


def cfg(**kw: object) -> PredictConfig:
    base = {
        "window": 1,
        "top_k": 10,
        "threshold": 0.0,
        "min_votes": 1,
        "aggregation": "max",
    }
    return PredictConfig(**(base | kw))  # ty: ignore[invalid-argument-type]


def test_predict_keeps_every_code_with_no_limits() -> None:
    assert predict(HITS, cfg()) == {"I10", "E119", "N390", "R519"}


def test_predict_threshold_applies_to_the_combined_score() -> None:
    assert predict(HITS, cfg(threshold=7.0)) == {"I10", "N390"}
    assert predict(HITS, cfg(threshold=11.0, aggregation="sum")) == {"I10", "N390"}
    assert predict(HITS, cfg(threshold=13.0)) == set()


def test_predict_votes_and_top_k() -> None:
    assert predict(HITS, cfg(min_votes=2)) == {"I10", "N390"}
    assert predict(HITS, cfg(top_k=1)) == {"I10", "R519"}


def test_score_counts_billable_three_character_codes() -> None:
    s = score([{"I10"}], [{"I10", "N390"}], BILLABLE)
    assert s.micro_precision == 1.0
    assert s.micro_recall == 0.5


def test_score_leaves_out_gold_codes_that_are_not_billable() -> None:
    s = score([{"I10", "R519"}], [{"I10", "R51"}], BILLABLE)
    assert (s.micro_precision, s.micro_recall) == (0.5, 1.0)


def test_prefix_view_finds_a_gold_header_by_a_code_under_it() -> None:
    s = score([{"I10", "R519"}], [{"I10", "R51"}], BILLABLE, prefix=True)
    assert (s.micro_precision, s.micro_recall) == (1.0, 1.0)


def test_prefix_view_uses_each_predicted_code_once() -> None:
    s = score([{"W19XXXA"}], [{"W19XXX", "W19"}], BILLABLE, prefix=True)
    assert s.micro_recall == 0.5


def test_micro_and_macro_differ_when_notes_differ_in_size() -> None:
    preds = [{"I10"}, {"E119", "N390", "M5450"}]
    golds = [{"I10"}, {"E119"}]
    s = score(preds, golds, BILLABLE)
    assert s.micro_precision == pytest.approx(2 / 4)
    assert s.macro_precision == pytest.approx((1 + 1 / 3) / 2)
    assert s.predicted_per_note == 2.0


def test_gold_breakdown_sorts_codes_by_how_they_sit_in_the_release() -> None:
    g = gold_breakdown(
        [{"I10", "N390", "R51"}, {"M545", "I10"}], BILLABLE, frozenset({"R51", "I10"})
    )
    assert (g.billable, g.billable_three_character) == (3, 2)
    assert (g.category_headers, g.not_billable_other, g.total) == (1, 1, 5)


class FakeRetriever:
    name = "bm25"

    def __init__(self) -> None:
        self.calls = 0

    def correct_query(self, query: str) -> str:
        return query

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        self.calls += 1
        code = "I10" if "pressure" in query else "E119"
        return [SearchResult(1, code, "", 10.0, "")][:top_k]


def test_search_notes_searches_a_repeated_chunk_once() -> None:
    fake = FakeRetriever()
    notes = ["High blood pressure noted. Sugar is high today."]
    cache: dict[str, list[tuple[str, float]]] = {}
    one = search_notes(fake, notes, window=1, cache=cache)
    calls = fake.calls
    search_notes(fake, notes, window=2, cache=cache)
    assert [c for c, _ in one[0][0]] == ["I10"]
    assert fake.calls == calls  # window 2 gives only the whole note, already searched


def test_tune_puts_the_best_micro_f1_first() -> None:
    hits = {1: [HITS]}
    rows = tune(hits, [{"I10"}], BILLABLE, [cfg(), cfg(threshold=10.0)])
    assert rows[0].cfg.threshold == 10.0
    assert rows[0].scores.micro_f1 == 1.0


def test_grid_uses_the_retrievers_own_score_scale() -> None:
    assert max(c.threshold for c in grid("tfidf")) == 0.5
    assert max(c.threshold for c in grid("bm25")) > 1


def make_zip(path: Path, members: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in members.items():
            archive.writestr(name, text)
    return path


def test_unpack_codiesp_unpacks_once(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "gold.zip", {"final_v4/dev/devD.tsv": "a\ti10\n"})
    codiesp_dir = tmp_path / "gold" / "final_v4"
    assert unpack_codiesp(zip_path, codiesp_dir) is True
    assert (codiesp_dir / "dev" / "devD.tsv").read_text() == "a\ti10\n"
    assert unpack_codiesp(zip_path, codiesp_dir) is False


def test_unpack_codiesp_refuses_paths_outside_the_folder(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "bad.zip", {"../escaped.txt": "x"})
    with pytest.raises(ValueError, match="unsafe path"):
        unpack_codiesp(zip_path, tmp_path / "gold" / "final_v4")
    assert not (tmp_path / "escaped.txt").exists()


def test_unpack_codiesp_needs_the_zip(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="zip not found"):
        unpack_codiesp(tmp_path / "missing.zip", tmp_path / "gold" / "final_v4")


def test_unpack_codiesp_checks_the_top_folder(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "gold.zip", {"other/readme.txt": "x"})
    with pytest.raises(FileNotFoundError, match="did not contain"):
        unpack_codiesp(zip_path, tmp_path / "gold" / "final_v4")
