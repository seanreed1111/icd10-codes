"""Runtime settings, read from ICD10_* environment variables or a .env file.

ICD10_RELEASE picks the code-set release (a key of releases.RELEASES, such as "2027").
ICD10_DATA_DIR points at the data folder; it defaults to data/ in the repository.
ICD10_BENCHMARK_DIR holds the lookup benchmark's cases (benchmarks/lookup/ by default), and
ICD10_RESULTS_DIR is where reports go (results/ by default).
ICD10_SEARCH_USES_TFIDF switches search from BM25 (the default, false) to TF-IDF (true).
ICD10_CODIESP_ZIP is the CodiEsp gold zip kept in the repository, and ICD10_CODIESP_DIR the
folder with train/, dev/ and test/ that icd10-note-eval unpacks it to.
"""

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from icd10_codes.releases import DEFAULT_RELEASE, RELEASES, Release

# src/icd10_codes/settings.py -> repository root. The data folder ships with the repo, not
# the wheel, so an installed copy needs ICD10_DATA_DIR.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ICD10_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    release: str = DEFAULT_RELEASE
    data_dir: Path = PROJECT_ROOT / "data"
    benchmark_dir: Path = PROJECT_ROOT / "benchmarks" / "lookup"
    results_dir: Path = PROJECT_ROOT / "results"
    search_uses_tfidf: bool = False  # True: TF-IDF instead of BM25 (the default)
    codiesp_zip: Path = (
        PROJECT_ROOT / "data" / "test-datasets" / "codiesp" / "codiesp-gold.zip"
    )
    codiesp_dir: Path = (
        PROJECT_ROOT
        / "data"
        / "test-datasets"
        / "codiesp"
        / "gold"
        / "final_dataset_v4_to_publish"
    )

    @field_validator("release")
    @classmethod
    def _known_release(cls, value: str) -> str:
        if value not in RELEASES:
            known = ", ".join(sorted(RELEASES))
            raise ValueError(f"unknown ICD-10-CM release {value!r}; known: {known}")
        return value

    @property
    def release_info(self) -> Release:
        return RELEASES[self.release]

    @property
    def raw_dir(self) -> Path:
        """Source files for the release, as published: data/raw/<release>/."""
        return self.data_dir / "raw" / self.release

    @property
    def processed_dir(self) -> Path:
        """Files built from the raw ones: data/processed/<release>/."""
        return self.data_dir / "processed" / self.release

    @property
    def codes_path(self) -> Path:
        """Billable codes joined to their category, section and chapter (Parquet)."""
        return self.processed_dir / "codes-enriched.parquet"

    @property
    def notes_path(self) -> Path:
        """Excludes, code-first, code-also and use-additional-code notes (Parquet)."""
        return self.processed_dir / "coding-notes.parquet"

    @property
    def seventh_characters_path(self) -> Path:
        """7th-character meanings and where each list is defined (Parquet)."""
        return self.processed_dir / "seventh-characters.parquet"

    @property
    def index_dir(self) -> Path:
        """Saved search indexes, one folder per retriever (rebuilt when stale)."""
        return self.processed_dir / "index"

    @property
    def index_defaults_path(self) -> Path:
        """The CDC Index's default code for each term's words (Parquet)."""
        return self.processed_dir / "index-defaults.parquet"

    @property
    def index_words_path(self) -> Path:
        """Words the Index points elsewhere, and other forms of its words (Parquet)."""
        return self.processed_dir / "index-words.parquet"

    @property
    def family_history_path(self) -> Path:
        """Each condition's family-history code, from the tabular list (Parquet)."""
        return self.processed_dir / "family-history.parquet"
