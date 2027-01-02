"""Parse the CDC/NCHS ICD-10-CM release files into polars tables.

Inputs are the files CDC publishes for each release:

- the codes file (icd10cm-codes-<release>.txt): one billable code per line, the code
  left-aligned in the first 8 characters and its description after it;
- the tabular list XML (icd10cm-tabular-<release>.xml): chapters, sections and the
  3-character categories with their descriptions and notes;
- the Alphabetic Index XML (icd10cm-index-<release>.xml): the terms coders look up, each
  with a code or a "see" reference;
- the neoplasm table XML (icd10cm-neoplasm-<release>.xml): the Index's table of tumors by
  body site and behavior;
- the drug table XML (icd10cm-drug-<release>.xml): the Index's Table of Drugs and Chemicals,
  with the poisoning codes for each substance.

The parsed tables keep the column names the rest of the package uses.
"""

import re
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


def _title(term: ET.Element) -> str:
    """A term's title without its nonessential modifiers (the <nemod> parentheses).

    Text after the modifiers is kept only when it runs on from them with no space:
    "Cancer(o)phobia" is "Cancerphobia", not "Cancer", and "autonomic(poly)neuropathy" is
    "autonomic neuropathy". A separate word after them ("liver (diffuse) NEC") is left out.
    """
    title = term.find("title")
    if title is None:
        raise ValueError(f"<{term.tag}> has no <title>")
    text = title.text or ""
    for modifier in title.findall("nemod"):
        tail = modifier.tail or ""
        if re.match(r"[^\W\d_]", tail) and len(modifier.text or "") > len("(oo)"):
            text += f" {tail}"  # "(poly)neuropathy": the modifier is a prefix
        elif re.match(r"-?[^\W\d_]", tail):
            text += tail
    return " ".join(text.split())


def _modifiers(term: ET.Element) -> list[str]:
    """A term's nonessential modifiers: each parenthesized group in its <nemod>.

    "Infection, urinary (tract)" gives ["tract"]; ICD-10-CM's convention is that these
    words may or may not be in the diagnosis without changing the code.
    """
    title = term.find("title")
    nemod = title.find("nemod") if title is not None else None
    text = "".join(nemod.itertext()) if nemod is not None else ""
    return [" ".join(g.split()) for g in re.findall(r"\(([^()]*)\)", text) if g.strip()]


# Main terms the Index splits by kind, and the kind it means when it doesn't say: an
# ordinary fracture is under "Fracture, traumatic", not "Fracture, pathological".
USUAL_MAIN_TERMS = {"fracture": "fracture, traumatic", "wound": "wound, open"}


def main_term_name(title: str) -> str:
    """The name references use for a main term: its first part ("Calculus, calculi").

    A less usual kind of a term split by kind ("Fracture, pathological") keeps its title.
    """
    first = title.split(",")[0].strip()
    usual = USUAL_MAIN_TERMS.get(first.lower(), title.lower())
    return first if title.lower() == usual else title


def read_index_entries(path: Path) -> pl.DataFrame:
    """Read every Alphabetic Index term that has a code or a reference.

    Returns columns term, ICD10-CM-CODE, see, see_also, lookup, titles and modifiers; each
    row has a code, a see target, a see_also target, or several of them. titles is the path
    from the main term as a list, one title per level, and term is that path joined with
    ", " ("Abscess, brain"). modifiers lists the nonessential modifiers (the <nemod>
    parenthesized groups) of every title on the path, each group once. lookup is the path
    with the main term cut to its first comma-separated part (see main_term_name), the form
    "see" references use: the main term "Calculus, calculous, calculi" with subterm
    "gallbladder" has lookup "Calculus, gallbladder". Codes lose their dot and any trailing
    "-" (partial codes such as H35.0- stay partial), and a term that gives a subcategory
    ("Earache", H92.0) has that as its code. "See" sends a coder to another term; "see
    also" only suggests one, though some terms have nothing else ("Flat, foot" says "see
    also Deformity, limb, flat foot").
    """
    root = ET.parse(path).getroot()
    rows: list[
        tuple[str, str | None, str | None, str | None, str, list[str], list[str]]
    ] = []

    def walk(term: ET.Element, path_titles: list[str], path_mods: list[str]) -> None:
        titles = [*path_titles, _title(term)]
        mods = [*path_mods, *(m for m in _modifiers(term) if m not in path_mods)]
        text = ", ".join(t for t in titles if t)
        lookup = ", ".join(t for t in [main_term_name(titles[0]), *titles[1:]] if t)
        # A few terms give a whole subcategory or category instead of a code: "Earache"
        # has <subcat>H92.0</subcat>.
        codes = (term.findtext(tag) for tag in ("code", "subcat", "seecat"))
        code = next((c for c in codes if c), None)
        see, see_also = (
            " ".join((term.findtext(tag) or "").split()) or None
            for tag in ("see", "seeAlso")
        )
        code_text = code.strip().replace(".", "").rstrip("-") if code else None
        if code_text or see or see_also:
            rows.append((text, code_text, see, see_also, lookup, titles, mods))
        for child in term.findall("term"):
            walk(child, titles, mods)

    for main_term in root.iter("mainTerm"):
        walk(main_term, [], [])
    return pl.DataFrame(rows, schema=_INDEX_SCHEMA, orient="row")


_INDEX_SCHEMA = {
    "term": pl.String,
    CODE_COLUMN: pl.String,
    "see": pl.String,
    "see_also": pl.String,
    "lookup": pl.String,
    "titles": pl.List(pl.String),
    "modifiers": pl.List(pl.String),
}

# The neoplasm table's columns, by the words the Index's references use for them.
NEOPLASM_BEHAVIORS = {
    "2": "malignant",
    "3": "secondary",
    "4": "in situ",
    "5": "benign",
    "6": "uncertain behavior",
    "7": "unspecified behavior",
}
ACCIDENTAL_POISONING_COLUMN = "2"


def _read_table_entries(path: Path, lead_titles: dict[str, list[str]]) -> pl.DataFrame:
    """Read one of the Index's tables as entries like read_index_entries' own.

    lead_titles maps a column number to the titles its terms start with. A row with no
    codes that points to another row keeps that reference, with the lead titles' last
    part added ("gastric - see Neoplasm, stomach").
    """
    rows: list[
        tuple[str, str | None, str | None, str | None, str, list[str], list[str]]
    ] = []

    def walk(term: ET.Element, path_titles: list[str], path_mods: list[str]) -> None:
        mods = [*path_mods, *(m for m in _modifiers(term) if m not in path_mods)]
        cells = {c.get("col"): (c.text or "").strip(" -") for c in term.findall("cell")}
        reference = term.findtext("see") or (
            None if cells else term.findtext("seeAlso")
        )
        for column, lead in lead_titles.items():
            code = cells.get(column, "").replace(".", "") or None
            see = None
            if code is None and reference is not None:
                see = f"{' '.join(reference.split())}, {lead[-1]}"
            if code is not None or see is not None:
                titles = [*lead, *path_titles]
                text = ", ".join(titles)
                rows.append((text, code, see, None, text, titles, mods))
        for child in term.findall("term"):
            walk(child, [*path_titles, _title(child)], mods)

    for main_term in ET.parse(path).getroot().iter("mainTerm"):
        title = _title(main_term)
        # The neoplasm table is one tree under "Neoplasm, neoplastic".
        own_name = main_term_name(title) in {lead[0] for lead in lead_titles.values()}
        walk(main_term, [] if own_name else [title], [])
    return pl.DataFrame(rows, schema=_INDEX_SCHEMA, orient="row")


def read_neoplasm_entries(path: Path) -> pl.DataFrame:
    """Read the Index's neoplasm table: six terms for each body site, one per behavior.

    The one for malignant at the cervix is "Neoplasm, malignant, cervix".
    """
    return _read_table_entries(
        path, {col: ["Neoplasm", name] for col, name in NEOPLASM_BEHAVIORS.items()}
    )


def read_drug_entries(path: Path) -> pl.DataFrame:
    """Read the Index's Table of Drugs and Chemicals: "Poisoning, Heroin" and the like.

    Only the codes for accidental poisoning are read. The Index has coders take those
    when nothing says the poisoning was on purpose; self-harm, assault, adverse effects
    and underdosing have columns of their own, which are left out.
    """
    return _read_table_entries(path, {ACCIDENTAL_POISONING_COLUMN: ["Poisoning"]})


def read_index_terms(path: Path) -> pl.DataFrame:
    """Read every Alphabetic Index term that names a code: columns term, ICD10-CM-CODE."""
    return (
        read_index_entries(path)
        .filter(pl.col(CODE_COLUMN).is_not_null())
        .select("term", CODE_COLUMN)
    )


def read_tabular_inclusion_terms(path: Path) -> pl.DataFrame:
    """Read the tabular list's inclusion terms: columns term and ICD10-CM-CODE.

    These are the notes under a code's <includes> and <inclusionTerm>, such as "high
    blood pressure" under I10. The code is the one the note sits under, without its dot;
    it may be a category or subcategory rather than a billable code.
    """
    root = ET.parse(path).getroot()
    terms: list[str] = []
    codes: list[str] = []
    for diag in root.iter("diag"):
        code = _text(diag, "name").replace(".", "")
        for tag in ("includes", "inclusionTerm"):
            for block in diag.findall(tag):
                for note in block.findall("note"):
                    text = " ".join((note.text or "").split())
                    if text:
                        terms.append(text)
                        codes.append(code)
    return pl.DataFrame(
        {"term": terms, CODE_COLUMN: codes},
        schema={"term": pl.String, CODE_COLUMN: pl.String},
    )


NOTE_KINDS = ("excludes1", "excludes2", "codeFirst", "codeAlso", "useAdditionalCode")


def read_tabular_notes(path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read the coding instructions that sit on codes in the tabular list.

    Returns two tables:

    - notes: ICD10-CM-CODE (the code the note sits on, without its dot), kind (one of
      NOTE_KINDS) and note. A note on a category or subcategory applies to every code
      under it.
    - seventh_characters: ICD10-CM-CODE (where the 7th-character list is defined),
      character and meaning, from <sevenChrDef>.

    Notes on chapters and sections are not included.
    """
    root = ET.parse(path).getroot()
    notes: list[tuple[str, str, str]] = []
    sevenths: list[tuple[str, str, str]] = []
    for diag in root.iter("diag"):
        code = _text(diag, "name").replace(".", "")
        for kind in NOTE_KINDS:
            for block in diag.findall(kind):
                for note in block.findall("note"):
                    text = " ".join((note.text or "").split())
                    if text:
                        notes.append((code, kind, text))
        for definition in diag.findall("sevenChrDef"):
            for ext in definition.findall("extension"):
                char = ext.get("char")
                if char:
                    sevenths.append((code, char, " ".join((ext.text or "").split())))
    return (
        pl.DataFrame(
            notes,
            schema={CODE_COLUMN: pl.String, "kind": pl.String, "note": pl.String},
            orient="row",
        ),
        pl.DataFrame(
            sevenths,
            schema={
                CODE_COLUMN: pl.String,
                "character": pl.String,
                "meaning": pl.String,
            },
            orient="row",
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
