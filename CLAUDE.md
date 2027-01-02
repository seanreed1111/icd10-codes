# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose

Look up ICD-10-CM diagnosis codes from a natural-language condition description, for nurses and clinical staff. A search returns the best matching codes with their category description and the sibling codes in the same 3-character category, so the user can confirm the right level of specificity. The tool suggests codes; a person confirms them.

A second, research path (`icd10-note-eval`, `src/icd10_codes/note_eval.py`) tries to predict every diagnosis code for a whole clinical note from the CodiEsp benchmark.

## Commands

This project uses `uv` for dependencies, `ruff` for lint and format, `ty` for types and `pytest` for tests. Dev tools live in the `dev` dependency group, which `uv sync` installs by default.

```bash
# Install dependencies
uv sync

# Search from the terminal (entry point icd10-search = icd10_codes.cli:app)
uv run icd10-search "type 2 diabetes with hyperglycemia" -k 3 -s

# Rebuild a release's data from the CMS zips (downloads them unless both zips are given)
uv run icd10-refresh-data --release 2027 --descriptions-zip D.zip --tables-zip T.zip --compare-to OLD_codes.txt

# Lookup benchmark: hit@1, hit@5 and MRR for phrase to code (writes results/lookup_benchmark_*.md)
uv run icd10-benchmark run

# Note-coding evaluation on CodiEsp: tune on train, score on dev (about 8 minutes with BM25)
uv run icd10-note-eval unpack   # once per clone: unpacks codiesp-gold.zip
uv run icd10-note-eval run

# Streamlit demo page (Streamlit is in the demo dependency group)
uv run --group demo streamlit run demo/streamlit_app.py

# Lint, format, types, tests (the same checks CI runs)
uv run ruff check .
uv run ruff format --check .
uv run ty check src/ scripts/ examples/ tests/ demo/
uv run pytest
```

## Architecture

### Lookup path

- `src/icd10_codes/settings.py`: pydantic-settings `Settings` with `ICD10_RELEASE` (default `2027`, must be a key of `RELEASES` in `releases.py`) and `ICD10_DATA_DIR` (default `data/`). Paths are `data/raw/<release>/` and `data/processed/<release>/`.
- `src/icd10_codes/refresh.py` (`icd10-refresh-data`): downloads the two CMS zips with httpx2 (or takes local zips), keeps `codes.txt`, `tabular.xml`, `index.xml`, `neoplasm.xml` and `drugs.xml` in `data/raw/<release>/`, and writes `codes-enriched.parquet`, `categories.csv`, `sections.csv`, `chapters.csv` and, with `--compare-to`, `changes.md` to `data/processed/<release>/`. Parsing and the `code[:3]` join live in `cdc_files.py` (polars).
- `src/icd10_codes/knowledge_base.py`: `KnowledgeBase` loads `Settings().codes_path` (or a CSV/Parquet path you pass) into `ICD10Code` dataclasses and can save to and load from Parquet.
- `src/icd10_codes/synonyms.py`: builds `description_aliases` from tabular inclusion terms, Alphabetic Index terms and resolved "see" and "see also" references, each also in its `lay_terms.py` rewrite; terms on a category or partial code go to every billable code under it; the benchmark's held-out Index terms are left out.
- `src/icd10_codes/guidance.py`: `GuidanceIndex.for_code` gathers Excludes1/2, code-first, code-also and use-additional-code notes from every level above a code (from `coding-notes.parquet`) and the meaning of its 7th character (from `seventh-characters.parquet`); `icd10-search -g` prints them.
- `src/icd10_codes/retriever.py`: the `Retriever` Protocol with `Bm25Retriever` (default; bm25s, stop words keep with/without/not/no/nor) and `TfidfRetriever` (`ICD10_SEARCH_USES_TFIDF=true`). Both index descriptions plus aliases, score a code by its best text (`SearchResult.matched_text`), put the general code first among near-ties (`NEAR_TIE`, `FILLER_WORDS`), score pregnancy/newborn and with/without-contradicting codes, and those in `NEEDS_A_WORD` (later encounter, open fracture, assault, self-harm, remission, secondary cancer, history), at `CONTEXT_PENALTY` unless the query says so, add a hyphen the code set uses ("preeclampsia"), fix one-edit typos with rapidfuzz (`correct_query` shows the result), say whether the first result answers the query or only shares a stray word (`is_good_match`, `GOOD_MATCH_SHARE`; the CLI and the demo page then say "no good match"), and save/load their index without pickle. `search_with_siblings` adds every code in the same 3-character category.
- `src/icd10_codes/index_defaults.py`: `build_index_defaults` maps each Alphabetic Index term's words (`term_key`) and their other forms to the one billable code the Index gives it, in layers of keys (`Layer`) where a later one only fills gaps: the Index and its neoplasm table, tabular inclusion terms, references, the drug table, optional words, word forms. `build_index_words` lists the words the Index points elsewhere ("ache" to "pain") and word forms ("testicular" to "testis", "sprained" to "sprain"). `DefaultFirstRetriever` wraps a retriever and puts the default code first, trying the words as typed, then rewritten, then reworded with that list or with a word split or joined ("collarbone"). Written to `index-defaults.parquet` and `index-words.parquet` by `icd10-refresh-data`, held-out benchmark terms left out.
- `src/icd10_codes/index_references.py`: `IndexReferences.code_for` follows a "see" or "see also" reference ("infarct, myocardium") through the Index's term tree to a code, matching any form of each title's word (`word_forms`) and going on to the target's subterm for what the referring term was about.
- `src/icd10_codes/family_history.py`: `build_family_history` turns the tabular list's "Conditions classifiable to ..." notes under Z80 to Z84 into each code's family-history code (`family-history.parquet`); `FamilyHistoryRetriever` uses it for "family history of X". It is the outermost wrapper from `load_retriever()`, around `DefaultFirstRetriever`, around `LayTermRetriever`, around BM25 or TF-IDF.
- `src/icd10_codes/lay_terms.py`: `LAY_TERMS` (hand-written, 149 entries), `WHOLE_QUERY_TERMS` (9, only when they are the whole query) and `LayTermRetriever`: it fixes typos with the wrapped retriever, then rewrites everyday words and abbreviations ("COPD") into the code set's words. Prefer following the Index (`index_references.py`) to a new entry. Don't add entries just to pass benchmark phrases; the everyday benchmark can't measure this list fairly.
- `src/icd10_codes/index_cache.py`: `load_retriever()` loads the saved index from `data/processed/<release>/index/<name>/` (git-ignored) or builds and saves it; `meta.json` holds the codes file's SHA-256 and `INDEX_VERSIONS`. Bump `INDEX_VERSIONS` when a retriever's parameters change.
- `src/icd10_codes/cli.py`: Typer CLI behind the `icd10-search` command. It loads the saved index (building it on the first run after a data change) and warns on stderr when the release is past its effective dates.

### Lookup benchmark

- `src/icd10_codes/benchmark.py` (`icd10-benchmark`): scores any object with `search(query, top_k)` (the `Searcher` Protocol) on three case sets: `tests/data/test_v1.json`, `benchmarks/lookup/lay-phrases.jsonl` and `benchmarks/lookup/index-terms-heldout.jsonl`. A case is `{"phrase": ..., "codes": [...]}`; any listed code counts as right.
- The held-out Index terms must stay out of any synonym index and out of `index-defaults.parquet`, or the benchmark leaks.

### Research path

- `src/icd10_codes/note_eval.py` (`icd10-note-eval`) unpacks `codiesp-gold.zip` (`ICD10_CODIESP_ZIP`) into the git-ignored `ICD10_CODIESP_DIR` when it's missing, reads gold diagnoses from `trainD.tsv` and `devD.tsv` there, splits each English note into sentence windows plus the whole note, searches each with `load_retriever()`, and predicts codes by top_k, score threshold, votes and max/sum. It tunes those on train (500 notes), scores the best on dev (250 notes) with micro and macro P/R/F1, and never reads test. Billable gold codes (3-character ones included) are the main score; gold codes not billable in the release are scored in a second view by prefix match.

### ICD-10-CM hierarchy

```
Chapter (22)  →  Section (297)  →  Category (1,921, 3-char codes)  →  Code (74,880, 4–7 chars)
```

## Key file paths

| Path | Contents |
|------|----------|
| `data/raw/2027/codes.txt` | 74,880 billable codes as CDC publishes them (source of truth) |
| `data/raw/2027/tabular.xml` | Tabular list: chapters, sections, categories |
| `data/raw/2027/index.xml` | Alphabetic Index: synonyms and benchmark terms |
| `data/raw/2027/neoplasm.xml`, `drugs.xml` | The Index's tables of neoplasms and of drugs and chemicals |
| `data/processed/2027/codes-enriched.parquet` | Joined output used by `KnowledgeBase` |
| `data/processed/2027/changes.md` | Codes added, deleted and revised since April 1, 2026 |
| `data/test-datasets/codiesp/codiesp-gold.zip` | CodiEsp v4 gold (CC BY 4.0), the only copy in git; `icd10-note-eval unpack` unpacks it to the git-ignored `gold/` (`ICD10_CODIESP_DIR`) |
| `tests/data/test_v1.json` | Integration cases (`condition`, `expected_code`) |
| `.github/workflows/python-checks.yml` | CI: code-health, ruff, ty + pytest, zizmor |

## Notes

- Use **polars** for all data processing. Do not use pandas.
- `ty` (not mypy) is the type checker; config is under `[tool.ty]` in `pyproject.toml`.
- Ruff formats only `.py` files here; Markdown is excluded under `[tool.ruff.format]`.
- Pre-commit runs `ruff-check` (not the legacy `ruff` hook id) and `ruff-format`. Install with `uv run pre-commit install`. Keep the hook's `rev` equal to the ruff version in `uv.lock`.
- GitHub Actions: pin every action to a full commit SHA, keep `permissions: contents: read`, use `persist-credentials: false` on checkout, and never use `pull_request_target`. zizmor fails CI on findings.
- Raw data is the CDC/NCHS ICD-10-CM FY2027 release, effective October 1, 2026 through September 30, 2027. A new release goes in `RELEASES`, then `icd10-refresh-data`, then `DEFAULT_RELEASE`.
- Code is MIT licensed (`LICENSE`).
