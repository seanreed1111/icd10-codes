"""Download a release's CDC/NCHS files and rebuild the processed data from them.

    uv run icd10-refresh-data                      # release from ICD10_RELEASE (default 2027)
    uv run icd10-refresh-data --release 2027 --compare-to path/to/old-codes.parquet
    uv run icd10-refresh-data --descriptions-zip a.zip --tables-zip b.zip   # offline

Writes:

- data/raw/<release>/codes.txt, tabular.xml, index.xml, neoplasm.xml, drugs.xml: the
  release files as published
- data/processed/<release>/codes-enriched.parquet: what KnowledgeBase loads
- data/processed/<release>/categories.csv, sections.csv, chapters.csv
- data/processed/<release>/changes.md when --compare-to is given
"""

import asyncio
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import httpx2
import polars as pl
import typer

from icd10_codes.cdc_files import (
    CODE_COLUMN,
    diff_codes,
    enrich_codes,
    read_codes_txt,
    read_drug_entries,
    read_index_entries,
    read_neoplasm_entries,
    read_tabular_inclusion_terms,
    read_tabular_notes,
    read_tabular_xml,
)
from icd10_codes.family_history import build_family_history
from icd10_codes.index_defaults import build_index_defaults, build_index_words
from icd10_codes.releases import RELEASES, Release
from icd10_codes.settings import Settings
from icd10_codes.synonyms import HELD_OUT_FILE, build_aliases, load_held_out_terms

# Zip member names differ a little between releases (icd10c-tabular-April-1-2026.xml,
# icd10cm-tabular-2027.xml, ...), so members are found by pattern; addenda files, which
# list only the changes, are skipped. Each file is written under a fixed name, never under
# the member's own path.
MEMBER_PATTERNS: dict[str, tuple[str, re.Pattern[str]]] = {
    "codes.txt": (
        "descriptions",
        re.compile(r"(^|/)icd10cm[-_]codes[-_](?!addenda)[^/]*\.txt$", re.I),
    ),
    "tabular.xml": (
        "tables",
        re.compile(r"(^|/)icd10cm?[-_]tabular[-_](?!addenda)[^/]*\.xml$", re.I),
    ),
    "index.xml": (
        "tables",
        re.compile(r"(^|/)icd10cm[-_]index[-_](?!addenda)[^/]*\.xml$", re.I),
    ),
    "neoplasm.xml": (
        "tables",
        re.compile(r"(^|/)icd10cm[-_]neoplasm[-_](?!addenda)[^/]*\.xml$", re.I),
    ),
    "drugs.xml": (
        "tables",
        re.compile(r"(^|/)icd10cm[-_]drug[-_](?!addenda)[^/]*\.xml$", re.I),
    ),
}

DOWNLOAD_TIMEOUT_SECONDS = 120.0


@dataclass
class RefreshResult:
    release: Release
    codes: int
    categories: int
    changes: dict[str, pl.DataFrame] | None


async def _download(client: httpx2.AsyncClient, url: str, dest: Path) -> None:
    async with client.stream("GET", url) as response:
        response.raise_for_status()
        with dest.open("wb") as fh:
            async for chunk in response.aiter_bytes():
                fh.write(chunk)


async def download_release_zips(
    release: Release, dest_dir: Path, client: httpx2.AsyncClient | None = None
) -> tuple[Path, Path]:
    """Download the release's two zips into dest_dir, side by side."""
    descriptions = dest_dir / "descriptions.zip"
    tables = dest_dir / "tables.zip"
    own_client = client is None
    if client is None:
        client = httpx2.AsyncClient(
            follow_redirects=True, timeout=DOWNLOAD_TIMEOUT_SECONDS
        )
    try:
        await asyncio.gather(
            _download(client, release.descriptions_zip_url, descriptions),
            _download(client, release.tables_zip_url, tables),
        )
    finally:
        if own_client:
            await client.aclose()
    return descriptions, tables


def extract_release_files(
    descriptions_zip: Path, tables_zip: Path, raw_dir: Path
) -> None:
    """Copy the codes file and the tabular, index and table XML files out of the zips."""
    zips = {"descriptions": descriptions_zip, "tables": tables_zip}
    raw_dir.mkdir(parents=True, exist_ok=True)
    for target, (zip_key, pattern) in MEMBER_PATTERNS.items():
        with zipfile.ZipFile(zips[zip_key]) as zf:
            matches = [n for n in zf.namelist() if pattern.search(n)]
            if len(matches) != 1:
                raise ValueError(
                    f"expected one file matching {pattern.pattern} in "
                    f"{zips[zip_key].name}, found {matches or 'none'}"
                )
            (raw_dir / target).write_bytes(zf.read(matches[0]))


def build_processed(
    raw_dir: Path,
    processed_dir: Path,
    held_out: frozenset[str] | set[str] = frozenset(),
) -> tuple[int, int]:
    """Build the processed tables from raw_dir. Returns (codes, categories) counts.

    The enriched table gets a description_aliases list per code from the tabular
    inclusion terms and the Alphabetic Index, leaving out the held_out terms (lower case).
    """
    codes = read_codes_txt(raw_dir / "codes.txt")
    chapters, sections, categories = read_tabular_xml(raw_dir / "tabular.xml")
    aliases = build_aliases(
        raw_dir / "tabular.xml", raw_dir / "index.xml", codes, held_out
    )
    enriched = enrich_codes(codes, categories).join(aliases, on=CODE_COLUMN, how="left")
    notes, seventh_characters = read_tabular_notes(raw_dir / "tabular.xml")
    processed_dir.mkdir(parents=True, exist_ok=True)
    enriched.write_parquet(processed_dir / "codes-enriched.parquet")
    notes.write_parquet(processed_dir / "coding-notes.parquet")
    entries = pl.concat(
        [
            read_index_entries(raw_dir / "index.xml"),
            read_neoplasm_entries(raw_dir / "neoplasm.xml"),
        ]
    )
    build_index_defaults(
        entries,
        codes,
        held_out,
        read_tabular_inclusion_terms(raw_dir / "tabular.xml"),
        read_drug_entries(raw_dir / "drugs.xml"),
    ).write_parquet(processed_dir / "index-defaults.parquet")
    build_index_words(entries).write_parquet(processed_dir / "index-words.parquet")
    build_family_history(raw_dir / "tabular.xml", codes, categories).write_parquet(
        processed_dir / "family-history.parquet"
    )
    seventh_characters.write_parquet(processed_dir / "seventh-characters.parquet")
    categories.write_csv(processed_dir / "categories.csv")
    sections.write_csv(processed_dir / "sections.csv")
    chapters.write_csv(processed_dir / "chapters.csv")
    return enriched.height, categories.height


def read_code_table(path: Path) -> pl.DataFrame:
    """Read ICD10-CM-CODE and description from a codes .txt, .csv or .parquet file."""
    if path.suffix == ".txt":
        return read_codes_txt(path)
    if path.suffix == ".parquet":
        df = pl.read_parquet(path)
    else:
        df = pl.read_csv(path, infer_schema=False)
    return df.select(CODE_COLUMN, "description")


def write_changes(changes: dict[str, pl.DataFrame], title: str, path: Path) -> None:
    """Write added, deleted and revised codes as a markdown report."""
    lines = [f"# {title}", ""]
    lines.append(
        f"{changes['added'].height} added, {changes['deleted'].height} deleted, "
        f"{changes['revised'].height} revised."
    )
    for kind in ("added", "deleted"):
        lines += [
            "",
            f"## {kind.capitalize()}",
            "",
            "| Code | Description |",
            "|---|---|",
        ]
        lines += [f"| {c} | {d} |" for c, d in changes[kind].iter_rows()]
    lines += ["", "## Revised", "", "| Code | Old description | New description |"]
    lines += ["|---|---|---|"]
    lines += [f"| {c} | {o} | {n} |" for c, o, n in changes["revised"].iter_rows()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def refresh(
    settings: Settings,
    descriptions_zip: Path | None = None,
    tables_zip: Path | None = None,
    compare_to: Path | None = None,
) -> RefreshResult:
    """Get the release's files (download unless both zips are given) and rebuild."""
    release = settings.release_info
    with tempfile.TemporaryDirectory() as tmp:
        if descriptions_zip is None or tables_zip is None:
            descriptions_zip, tables_zip = asyncio.run(
                download_release_zips(release, Path(tmp))
            )
        extract_release_files(descriptions_zip, tables_zip, settings.raw_dir)
    held_out = load_held_out_terms(settings.benchmark_dir / HELD_OUT_FILE)
    codes, categories = build_processed(
        settings.raw_dir, settings.processed_dir, held_out
    )
    changes = None
    if compare_to is not None:
        new = read_code_table(settings.raw_dir / "codes.txt")
        changes = diff_codes(read_code_table(compare_to), new)
        write_changes(
            changes,
            f"ICD-10-CM {release.label}: changes from {compare_to.name}",
            settings.processed_dir / "changes.md",
        )
    return RefreshResult(release, codes, categories, changes)


app = typer.Typer(help="Download an ICD-10-CM release and rebuild the processed data.")


@app.command()
def main(
    release: Annotated[
        str | None,
        typer.Option(
            help=f"Release to build ({', '.join(RELEASES)}); default ICD10_RELEASE"
        ),
    ] = None,
    descriptions_zip: Annotated[
        Path | None,
        typer.Option(help="Use this code descriptions zip instead of downloading it"),
    ] = None,
    tables_zip: Annotated[
        Path | None,
        typer.Option(
            help="Use this code tables (tabular and index) zip instead of downloading it"
        ),
    ] = None,
    compare_to: Annotated[
        Path | None,
        typer.Option(
            help="Earlier codes file (.txt, .csv or .parquet) to list changes against"
        ),
    ] = None,
) -> None:
    settings = Settings() if release is None else Settings(release=release)
    if (descriptions_zip is None) != (tables_zip is None):
        raise typer.BadParameter(
            "give both --descriptions-zip and --tables-zip, or neither"
        )
    result = refresh(settings, descriptions_zip, tables_zip, compare_to)
    typer.echo(
        f"Built ICD-10-CM {result.release.label}: {result.codes:,} billable codes in "
        f"{result.categories:,} categories -> {settings.processed_dir}"
    )
    if result.changes is not None:
        added, deleted, revised = (
            result.changes[k].height for k in ("added", "deleted", "revised")
        )
        typer.echo(
            f"Changes from {compare_to}: {added} added, {deleted} deleted, "
            f"{revised} revised (listed in {settings.processed_dir / 'changes.md'})"
        )
        for code, description in result.changes["deleted"].iter_rows():
            typer.echo(f"  - {code}  {description}")


if __name__ == "__main__":
    app()
