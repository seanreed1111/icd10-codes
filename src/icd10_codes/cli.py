"""CLI for looking up ICD-10-CM codes by natural-language condition description."""

from datetime import date

import typer

from icd10_codes.guidance import GuidanceIndex
from icd10_codes.index_cache import load_retriever
from icd10_codes.releases import Release
from icd10_codes.retriever import Retriever
from icd10_codes.settings import Settings

app = typer.Typer(help="Look up ICD-10-CM codes by natural-language condition.")


def release_warning(release: Release, today: date) -> str | None:
    """A warning when the code set in use is not in effect on today's date."""
    if release.is_effective_on(today):
        return None
    return (
        f"Warning: ICD-10-CM {release.label} is effective "
        f"{release.effective_from:%B %-d, %Y} to {release.effective_to:%B %-d, %Y}, "
        f"not on {today:%B %-d, %Y}. Codes may be out of date; set ICD10_RELEASE to a "
        "current release and run icd10-refresh-data."
    )


def no_good_match(query: str) -> str:
    """What to say instead of a code that shares only part of the phrase."""
    return (
        f'No good match for "{query}": the closest code fits only part of it. Try other '
        "words, such as the medical name or just the main symptom."
    )


def _echo_match(matched_text: str, description: str) -> None:
    """Show which alias matched, when it wasn't the description itself."""
    if matched_text != description:
        typer.echo(f'    matched: "{matched_text}"')


def _load_guidance() -> GuidanceIndex:
    settings = Settings()
    return GuidanceIndex.from_files(
        settings.notes_path, settings.seventh_characters_path
    )


def _echo_guidance(guidance: GuidanceIndex | None, code: str) -> None:
    """Print the code's 7th character and its coding notes, one per line."""
    if guidance is None:
        return
    found = guidance.for_code(code)
    if found.seventh_character is not None:
        seventh = found.seventh_character
        typer.echo(f"    7th character {seventh.character}: {seventh.meaning}")
    for note in found.notes:
        typer.echo(f"    {note.label} ({note.source}): {note.note}")


def _build_retriever() -> Retriever:
    typer.echo("Loading search index…", err=True)
    return load_retriever()


@app.command()
def search(
    query: str = typer.Argument(..., help="Natural-language condition description"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results to return"),
    siblings: bool = typer.Option(
        False, "--siblings", "-s", help="Include sibling codes from the same category"
    ),
    show_guidance: bool = typer.Option(
        False,
        "--guidance",
        "-g",
        help="Show each result's Excludes, code-first/also/additional notes and 7th character",
    ),
    closest: bool = typer.Option(
        False,
        "--closest",
        "-c",
        help="Show the closest codes even when none is a good match",
    ),
) -> None:
    warning = release_warning(Settings().release_info, date.today())
    if warning:
        typer.echo(warning, err=True)
    retriever = _build_retriever()
    guidance = _load_guidance() if show_guidance else None
    corrected = retriever.correct_query(query)
    if corrected != query:
        typer.echo(f'Searched for "{corrected}" (corrected from "{query}")')

    top = retriever.search(query, top_k=1)
    if top and not closest and not retriever.is_good_match(query, top[0]):
        typer.echo(no_good_match(query))
        typer.echo("Add --closest to see the closest codes anyway.")
        return

    if siblings:
        results = retriever.search_with_siblings(query, top_k=top_k)
        for r in results:
            typer.echo(f"\n[{r.rank}] {r.code}  score={r.score}")
            typer.echo(f"    {r.description}")
            _echo_match(r.matched_text, r.description)
            _echo_guidance(guidance, r.code)
            typer.echo(
                f"    Category: {r.category_code}  ({len(r.siblings)} sibling(s))"
            )
            for sib in r.siblings:
                marker = ">" if sib["code"] == r.code else " "
                typer.echo(f"      {marker} {sib['code']}  {sib['description']}")
    else:
        results = retriever.search(query, top_k=top_k)
        for r in results:
            typer.echo(f"\n[{r.rank}] {r.code}  score={r.score}")
            typer.echo(f"    {r.description}")
            _echo_match(r.matched_text, r.description)
            _echo_guidance(guidance, r.code)

    if not results:
        typer.echo("No results found.", err=True)


if __name__ == "__main__":
    app()
