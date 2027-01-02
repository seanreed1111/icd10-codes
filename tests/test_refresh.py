"""icd10-refresh-data: unpack a release's zips and rebuild the processed data."""

import asyncio
import zipfile
from pathlib import Path

import httpx2
import polars as pl
import pytest
from typer.testing import CliRunner

from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.refresh import (
    app,
    build_processed,
    download_release_zips,
    extract_release_files,
    refresh,
)
from icd10_codes.releases import RELEASES
from icd10_codes.settings import Settings

RELEASE_DIR = Path(__file__).parent / "data" / "release"


@pytest.fixture()
def release_zips(tmp_path: Path) -> tuple[Path, Path]:
    """Zips shaped like the CMS ones: files in folders, plus addenda to skip."""
    descriptions = tmp_path / "descriptions.zip"
    with zipfile.ZipFile(descriptions, "w") as zf:
        zf.write(RELEASE_DIR / "codes.txt", "Code Descriptions/icd10cm-codes-2027.txt")
        zf.writestr("Code Descriptions/icd10cm-codes-addenda-2027.txt", "A010 New\n")
        zf.writestr("Code Descriptions/icd10cm-order-2027.txt", "ignored\n")
    tables = tmp_path / "tables.zip"
    with zipfile.ZipFile(tables, "w") as zf:
        zf.write(
            RELEASE_DIR / "tabular.xml", "Table and Index/icd10cm-tabular-2027.xml"
        )
        zf.write(RELEASE_DIR / "index.xml", "Table and Index/icd10cm-index-2027.xml")
        zf.writestr("Table and Index/icd10cm-eindex-2027.xml", "<x/>")
        zf.write(
            RELEASE_DIR / "neoplasm.xml", "Table and Index/icd10cm_neoplasm_2027.xml"
        )
        zf.write(RELEASE_DIR / "drugs.xml", "Table and Index/icd10cm_drug_2027.xml")
        zf.writestr("Table and Index/icd10cm-drug-addenda-2027.xml", "<x/>")
    return descriptions, tables


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, release="2027", data_dir=tmp_path / "data")


def test_extract_writes_fixed_names(
    release_zips: tuple[Path, Path], tmp_path: Path
) -> None:
    raw = tmp_path / "raw"
    extract_release_files(*release_zips, raw)
    assert sorted(p.name for p in raw.iterdir()) == [
        "codes.txt",
        "drugs.xml",
        "index.xml",
        "neoplasm.xml",
        "tabular.xml",
    ]
    assert (raw / "codes.txt").read_bytes() == (RELEASE_DIR / "codes.txt").read_bytes()


def test_extract_fails_when_a_file_is_missing(tmp_path: Path) -> None:
    empty = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty, "w") as zf:
        zf.writestr("readme.txt", "nothing here")
    with pytest.raises(ValueError, match="found none"):
        extract_release_files(empty, empty, tmp_path / "raw")


def test_build_processed_output_loads_in_knowledge_base(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    assert build_processed(RELEASE_DIR, processed) == (5, 3)
    kb = KnowledgeBase(processed / "codes-enriched.parquet")
    assert [e.code for e in kb.entries] == ["A000", "A001", "A009", "I10", "I110"]
    assert kb.entries[4].category == "I11"
    assert kb.entries[4].chapter == 9
    assert kb.entries[3].description_aliases == ["high blood pressure", "hypertension"]
    assert pl.read_csv(processed / "categories.csv").height == 3
    assert (processed / "coding-notes.parquet").is_file()
    assert (processed / "seventh-characters.parquet").is_file()
    assert (processed / "index-defaults.parquet").is_file()
    assert (processed / "index-words.parquet").is_file()


def test_build_processed_leaves_out_held_out_terms(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    build_processed(RELEASE_DIR, processed, held_out={"high blood pressure"})
    kb = KnowledgeBase(processed / "codes-enriched.parquet")
    assert kb.entries[3].description_aliases == []


def test_refresh_from_zips_with_changes(
    release_zips: tuple[Path, Path], settings: Settings, tmp_path: Path
) -> None:
    old_codes = tmp_path / "old.csv"
    pl.DataFrame(
        {
            "ICD10-CM-CODE": ["A000", "A001", "A008"],
            "description": [
                "Cholera due to Vibrio cholerae 01, biovar cholerae",
                "Cholera eltor",
                "Old code",
            ],
        }
    ).write_csv(old_codes)
    result = refresh(settings, *release_zips, compare_to=old_codes)
    assert (result.codes, result.categories) == (5, 3)
    assert result.changes is not None
    assert result.changes["added"]["ICD10-CM-CODE"].to_list() == ["A009", "I10", "I110"]
    assert result.changes["deleted"]["ICD10-CM-CODE"].to_list() == ["A008"]
    assert result.changes["revised"]["ICD10-CM-CODE"].to_list() == ["A001"]
    report = (settings.processed_dir / "changes.md").read_text()
    assert "3 added, 1 deleted, 1 revised." in report
    assert "| A008 | Old code |" in report


def test_download_release_zips_uses_release_urls(tmp_path: Path) -> None:
    release = RELEASES["2027"]
    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(str(request.url))
        return httpx2.Response(
            200, content=b"zip bytes for " + request.url.path.encode()
        )

    async def run() -> tuple[Path, Path]:
        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler)
        ) as client:
            return await download_release_zips(release, tmp_path, client)

    descriptions, tables = asyncio.run(run())
    assert sorted(seen) == sorted(
        [release.descriptions_zip_url, release.tables_zip_url]
    )
    assert descriptions.read_bytes().endswith(b"code-descriptions-tabular-order.zip")
    assert tables.read_bytes().endswith(b"code-tables-tabular-index.zip")


def test_download_raises_on_http_error(tmp_path: Path) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(404)

    async def run() -> None:
        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler)
        ) as client:
            await download_release_zips(RELEASES["2027"], tmp_path, client)

    with pytest.raises(httpx2.HTTPStatusError):
        asyncio.run(run())


def test_cli_offline(
    release_zips: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ICD10_DATA_DIR", str(tmp_path / "data"))
    descriptions, tables = release_zips
    result = CliRunner().invoke(
        app,
        [
            "--release",
            "2027",
            "--descriptions-zip",
            str(descriptions),
            "--tables-zip",
            str(tables),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "5 billable codes in 3 categories" in result.output
    assert (tmp_path / "data/processed/2027/codes-enriched.parquet").exists()


def test_cli_needs_both_zips(release_zips: tuple[Path, Path]) -> None:
    result = CliRunner().invoke(app, ["--descriptions-zip", str(release_zips[0])])
    assert result.exit_code != 0
    assert "give both" in result.output
