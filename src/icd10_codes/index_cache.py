"""Build a retriever once, save its index, and load it on later runs.

The index for each retriever lives in data/processed/<release>/index/<name>/ with a
meta.json that records what it was built from: the SHA-256 of codes-enriched.parquet and
the retriever's settings. When either changes (a refresh, a new alias, new BM25
parameters), the index is rebuilt and saved again. Nothing is pickled.
"""

import hashlib
import json
import logging
from pathlib import Path

import polars as pl

from icd10_codes.family_history import FamilyHistoryRetriever
from icd10_codes.index_defaults import DefaultFirstRetriever
from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.lay_terms import EVERYDAY_WORDS, LayTermRetriever
from icd10_codes.retriever import Bm25Retriever, Retriever, TfidfRetriever
from icd10_codes.settings import Settings

log = logging.getLogger(__name__)

# Bump when a retriever's index format or parameters change, so old indexes rebuild.
INDEX_VERSIONS = {"bm25": "bm25-lucene-k1.5-b0.75-v1", "tfidf": "tfidf-1-2gram-v1"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(codes_path: Path, name: str) -> dict[str, str]:
    return {"codes_sha256": _sha256(codes_path), "index_version": INDEX_VERSIONS[name]}


def load_retriever(settings: Settings | None = None) -> Retriever:
    """The retriever Settings picks (BM25 unless ICD10_SEARCH_USES_TFIDF), from its cache.

    It is wrapped in layers, innermost first: everyday words and abbreviations ("COPD") are
    rewritten into medical terms; a query that matches a CDC Index term gets that term's
    default code first; "family history of X" gets X's family-history code first. The last
    two need the release's index-defaults.parquet, index-words.parquet and
    family-history.parquet.
    """
    settings = settings or Settings()
    worded = LayTermRetriever(_load_base_retriever(settings))
    if not settings.index_defaults_path.is_file():
        return worded
    kb = KnowledgeBase(settings.codes_path)
    defaults = DefaultFirstRetriever(
        worded,
        kb,
        pl.read_parquet(settings.index_defaults_path),
        pl.read_parquet(settings.index_words_path),
    )
    if not settings.family_history_path.is_file():
        return defaults
    return FamilyHistoryRetriever(
        defaults, kb, pl.read_parquet(settings.family_history_path)
    )


def _load_base_retriever(settings: Settings) -> Retriever:
    kb = KnowledgeBase(settings.codes_path)
    cls: type[TfidfRetriever] | type[Bm25Retriever] = (
        TfidfRetriever if settings.search_uses_tfidf else Bm25Retriever
    )
    directory = settings.index_dir / cls.name
    meta_path = directory / "meta.json"
    fingerprint = _fingerprint(settings.codes_path, cls.name)
    if meta_path.is_file():
        try:
            if json.loads(meta_path.read_text(encoding="utf-8")) == fingerprint:
                return cls.load(directory, kb, EVERYDAY_WORDS)
        except (OSError, ValueError, KeyError) as err:
            log.warning("rebuilding the %s index: %s", cls.name, err)
    retriever = cls(kb, correct_words=EVERYDAY_WORDS)
    retriever.save(directory)
    meta_path.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    return retriever
