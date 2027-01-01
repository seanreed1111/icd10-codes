"""load_retriever builds an index once, reuses it, and rebuilds it when the data changes."""

import json
from pathlib import Path

import polars as pl
import pytest

from icd10_codes.index_cache import load_retriever
from icd10_codes.retriever import Bm25Retriever, TfidfRetriever
from icd10_codes.settings import Settings


def _write_codes(settings: Settings, descriptions: list[str]) -> None:
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "ICD10-CM-CODE": [f"A00{i}" for i in range(len(descriptions))],
            "description": descriptions,
            "description_aliases": [[] for _ in descriptions],
            "category_code": ["A00"] * len(descriptions),
            "chapter": [1] * len(descriptions),
        }
    ).write_parquet(settings.codes_path)


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    s = Settings(_env_file=None, data_dir=tmp_path)
    _write_codes(s, ["Cholera due to Vibrio cholerae", "Cholera, unspecified"])
    return s


def test_builds_bm25_by_default_and_saves_it(settings: Settings) -> None:
    retriever = load_retriever(settings)
    assert isinstance(retriever, Bm25Retriever)
    meta = json.loads((settings.index_dir / "bm25" / "meta.json").read_text())
    assert set(meta) == {"codes_sha256", "index_version"}


def test_reuses_a_saved_index(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    load_retriever(settings)
    monkeypatch.setattr(
        Bm25Retriever, "save", lambda *_: pytest.fail("rebuilt instead of loading")
    )
    assert load_retriever(settings).search("cholera", top_k=1)


def test_rebuilds_when_the_codes_change(settings: Settings) -> None:
    load_retriever(settings)
    _write_codes(settings, ["Typhoid fever, unspecified"])
    results = load_retriever(settings).search("typhoid", top_k=1)
    assert results[0].description == "Typhoid fever, unspecified"


def test_rebuilds_when_the_saved_index_is_broken(settings: Settings) -> None:
    load_retriever(settings)
    (settings.index_dir / "bm25" / "params.index.json").write_text("not json")
    assert load_retriever(settings).search("cholera", top_k=1)


def test_tfidf_when_the_setting_says_so(settings: Settings) -> None:
    tfidf = settings.model_copy(update={"search_uses_tfidf": True})
    assert isinstance(load_retriever(tfidf), TfidfRetriever)
    assert (settings.index_dir / "tfidf" / "matrix.npz").is_file()
