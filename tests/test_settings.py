"""Settings: release choice and data paths from ICD10_* environment variables."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from icd10_codes.releases import DEFAULT_RELEASE, RELEASES
from icd10_codes.settings import Settings


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ICD10_RELEASE", raising=False)
    settings = Settings(_env_file=None)
    assert settings.release == DEFAULT_RELEASE
    assert settings.release_info is RELEASES[DEFAULT_RELEASE]
    assert settings.codes_path == (
        settings.data_dir / "processed" / DEFAULT_RELEASE / "codes-enriched.parquet"
    )


def test_env_vars(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ICD10_RELEASE", "2027")
    monkeypatch.setenv("ICD10_DATA_DIR", str(tmp_path))
    settings = Settings(_env_file=None)
    assert settings.raw_dir == tmp_path / "raw" / "2027"
    assert settings.processed_dir == tmp_path / "processed" / "2027"


def test_unknown_release_is_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown ICD-10-CM release '1999'"):
        Settings(_env_file=None, release="1999")
