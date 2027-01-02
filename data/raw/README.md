# ICD-10-CM source files

Each folder here holds one CDC/NCHS ICD-10-CM release, under fixed file names, as `uv run icd10-refresh-data` writes them:

| File | What it is |
|------|------------|
| `codes.txt` | Every billable code and its description, one per line, as CDC publishes it |
| `tabular.xml` | The tabular list: chapters, sections, three-character categories and their notes |
| `index.xml` | The Alphabetic Index of terms, the source of most synonyms in `description_aliases` |
| `neoplasm.xml` | The Index's neoplasm table: six codes per body site, one for each behavior |
| `drugs.xml` | The Index's Table of Drugs and Chemicals: poisoning, adverse effect and underdosing codes per substance |

## `2027/`

FY2027 release, effective October 1, 2026 through September 30, 2027.

- `codes.txt` comes from "Code Descriptions in Tabular Order" (`2027-code-descriptions-tabular-order.zip`).
- `tabular.xml`, `index.xml`, `neoplasm.xml` and `drugs.xml` come from "Code Tables, Tabular and Index" (`2027-code-tables-tabular-index.zip`).

Both zips are on the CMS ICD-10 page, https://www.cms.gov/medicare/coding-billing/icd-10-codes, and the same files are on the CDC/NCHS site, https://www.cdc.gov/nchs/icd/icd-10-cm/files.html. The addenda and external-cause index files are left out.

The tables built from these files are in `data/processed/2027/`:

| File | Rows | Columns |
|------|------|---------|
| `codes-enriched.parquet` | 74,880 | `ICD10-CM-CODE`, `description`, `category_code`, `category_description`, `section`, `chapter`, `description_aliases` (list) |
| `categories.csv` | 1,921 | `ICD10-CM-CODE`, `description`, `section`, `chapter` |
| `sections.csv` | 297 | `section_range`, `chapter`, `description` |
| `chapters.csv` | 22 | `chapter`, `description` |
| `coding-notes.parquet` | | `ICD10-CM-CODE` (the category or subcategory the note sits on), `kind`, `note` |
| `index-defaults.parquet` | 408,399 | `key` (an Index term's words, sorted), `ICD10-CM-CODE` (its default code), `term` |
| `index-words.parquet` | 15,890 | `words`, `replacement`, `kind` (`term`: words the Index points elsewhere, such as "ache" to "pain"; `form`: another form of a word, such as "testicular" and "testis") |
| `family-history.parquet` | 20,489 | `ICD10-CM-CODE`, `family_history_code` (the Z80 to Z84 code for a family history of it) |
| `seventh-characters.parquet` | | `ICD10-CM-CODE` (where the 7th-character list is defined), `character`, `meaning` |
| `changes.md` | | Codes added, deleted and revised since the April 1, 2026 update |

These are public US government data from CDC/NCHS.
