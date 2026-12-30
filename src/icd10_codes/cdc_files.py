"""Parse the CDC/NCHS ICD-10-CM release files into polars tables.

Inputs are the files CDC publishes for each release:

- the codes file (icd10cm-codes-<release>.txt): one billable code per line, the code
  left-aligned in the first 8 characters and its description after it;
- the tabular list XML (icd10cm-tabular-<release>.xml): chapters, sections and the
  3-character categories with their descriptions and notes.

The parsed tables keep the column names the rest of the package uses.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import polars as pl

CODE_COLUMN = "ICD10-CM-CODE"


def read_codes_txt(path: Path) -> pl.DataFrame:
    """Read the codes file into columns ICD10-CM-CODE and description."""
    codes: list[str] = []
    descriptions: list[str] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            parts = line.rstrip("\n").split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"{path}:{line_no}: expected a code and a description")
            codes.append(parts[0])
            descriptions.append(parts[1].strip())
    return pl.DataFrame({CODE_COLUMN: codes, "description": descriptions})


def _text(element: ET.Element, tag: str) -> str:
    child = element.find(tag)
    if child is None or child.text is None:
        raise ValueError(f"<{element.tag}> has no <{tag}>")
    return " ".join(child.text.split())


def read_tabular_xml(path: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Read chapters, sections and 3-character categories from the tabular list XML.

    Returns three tables:

    - chapters: chapter (int), description
    - sections: section_range, chapter, description
    - categories: ICD10-CM-CODE, description, section, chapter
    """
    # The file comes from CDC/CMS. Python's expat refuses external entities and limits
    # entity expansion, so ElementTree is safe enough for it.
    root = ET.parse(path).getroot()
    chapters: list[dict[str, object]] = []
    sections: list[dict[str, object]] = []
    categories: list[dict[str, object]] = []
    for chapter in root.iter("chapter"):
        chapter_no = int(_text(chapter, "name"))
        chapters.append({"chapter": chapter_no, "description": _text(chapter, "desc")})
        for section in chapter.iter("section"):
            section_range = section.get("id")
            if section_range is None:
                raise ValueError(f"a section in chapter {chapter_no} has no id")
            sections.append(
                {
                    "section_range": section_range,
                    "chapter": chapter_no,
                    "description": _text(section, "desc"),
                }
            )
            # Categories are the 3-character codes. Most sit directly under their
            # section, but the FY2027 file nests a few new ones (J4B under J47, K6A
            # under K68), so look at every diag in the section.
            for diag in section.iter("diag"):
                name = _text(diag, "name")
                if len(name) != 3:
                    continue
                categories.append(
                    {
                        CODE_COLUMN: name,
                        "description": _text(diag, "desc"),
                        "section": section_range,
                        "chapter": chapter_no,
                    }
                )
    return (
        pl.DataFrame(chapters, schema={"chapter": pl.Int64, "description": pl.String}),
        pl.DataFrame(
            sections,
            schema={
                "section_range": pl.String,
                "chapter": pl.Int64,
                "description": pl.String,
            },
        ),
        pl.DataFrame(
            categories,
            schema={
                CODE_COLUMN: pl.String,
                "description": pl.String,
                "section": pl.String,
                "chapter": pl.Int64,
            },
        ),
    )


def enrich_codes(codes: pl.DataFrame, categories: pl.DataFrame) -> pl.DataFrame:
    """Join each billable code to its 3-character category, section and chapter.

    Columns: ICD10-CM-CODE, description, category_code, category_description,
    section, chapter. Raises if a code's category is missing from the tabular list.
    """
    categories = categories.rename(
        {CODE_COLUMN: "category_code", "description": "category_description"}
    )
    enriched = (
        codes.with_columns(pl.col(CODE_COLUMN).str.slice(0, 3).alias("category_code"))
        .join(categories, on="category_code", how="left")
        .select(
            CODE_COLUMN,
            "description",
            "category_code",
            "category_description",
            "section",
            "chapter",
        )
    )
    orphans = enriched.filter(pl.col("chapter").is_null())[CODE_COLUMN].to_list()
    if orphans:
        raise ValueError(
            f"{len(orphans)} code(s) have no category in the tabular list, "
            f"such as {orphans[:5]}"
        )
    return enriched


def diff_codes(old: pl.DataFrame, new: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Compare two code tables (ICD10-CM-CODE, description).

    Returns tables of added codes, deleted codes and codes whose description changed
    (revised: ICD10-CM-CODE, old_description, new_description).
    """
    old_codes = old.select(CODE_COLUMN, "description")
    new_codes = new.select(CODE_COLUMN, "description")
    added = new_codes.join(old_codes, on=CODE_COLUMN, how="anti").sort(CODE_COLUMN)
    deleted = old_codes.join(new_codes, on=CODE_COLUMN, how="anti").sort(CODE_COLUMN)
    revised = (
        old_codes.join(new_codes, on=CODE_COLUMN, suffix="_new")
        .filter(pl.col("description") != pl.col("description_new"))
        .rename(
            {"description": "old_description", "description_new": "new_description"}
        )
        .sort(CODE_COLUMN)
    )
    return {"added": added, "deleted": deleted, "revised": revised}
