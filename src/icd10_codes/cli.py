"""CLI for looking up ICD-10-CM codes by natural-language condition description."""

from datetime import date

import typer

from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.releases import Release
from icd10_codes.retriever import TfidfRetriever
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


def _echo_match(matched_text: str, description: str) -> None:
    """Show which alias matched, when it wasn't the description itself."""
    if matched_text != description:
        typer.echo(f'    matched: "{matched_text}"')


def _build_retriever() -> TfidfRetriever:
    typer.echo("Loading knowledge base…", err=True)
    kb = KnowledgeBase()
    return TfidfRetriever(kb)


@app.command()
def search(
    query: str = typer.Argument(..., help="Natural-language condition description"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results to return"),
    siblings: bool = typer.Option(
        False, "--siblings", "-s", help="Include sibling codes from the same category"
    ),
) -> None:
    warning = release_warning(Settings().release_info, date.today())
    if warning:
        typer.echo(warning, err=True)
    retriever = _build_retriever()

    if siblings:
        results = retriever.search_with_siblings(query, top_k=top_k)
        for r in results:
            typer.echo(f"\n[{r.rank}] {r.code}  score={r.score}")
            typer.echo(f"    {r.description}")
            _echo_match(r.matched_text, r.description)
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

    if not results:
        typer.echo("No results found.", err=True)


if __name__ == "__main__":
    app()
