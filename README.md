# icd10-codes

A tool for looking up ICD-10-CM diagnosis codes by natural-language condition description, designed for nurses and clinical staff. Given a condition (e.g., "acute respiratory failure"), it returns the best matching code along with its category description and sibling codes so the user can confirm the correct level of specificity.

## CLI quick start

After running `uv sync` and building the enriched dataset (see [Setup](#setup) and [Usage](#usage) below), search from the terminal:

```bash
# Basic search — returns top 5 matches ranked by cosine similarity
uv run icd10-search "type 2 diabetes with hyperglycemia"

# Limit results
uv run icd10-search "acute respiratory failure" --top-k 3
uv run icd10-search "acute respiratory failure" -k 3

# Include sibling codes from the same 3-char category
uv run icd10-search "cholera unspecified" --siblings
uv run icd10-search "cholera unspecified" -s

# Combine flags
uv run icd10-search "chronic obstructive pulmonary disease" -k 3 -s
```

`uv sync` installs the `icd10_codes` package and its `icd10-search` command into the project's virtual environment, so with that environment active you can drop `uv run`:

```bash
icd10-search "type 2 diabetes with hyperglycemia" -k 3 -s
```

Everyday wording works too, because the search also covers the CDC's synonyms. When an alias matched rather than the description, the result says which:

```
$ uv run icd10-search "high blood pressure" -k 2

[1] I10  score=1.0
    Essential (primary) hypertension
    matched: "high blood pressure"

[2] R030  score=0.7797
    Elevated blood-pressure reading, without diagnosis of hypertension
    matched: "High, blood pressure, borderline"
```

Add `--guidance` (`-g`) to see each result's coding instructions from the tabular list: Excludes1 (never code together), Excludes2 (may code alongside), Code first, Code also, Use additional code, and what its 7th character means. Each note names the category or subcategory it comes from; chapter and section notes are not shown.

```
$ uv run icd10-search "type 2 diabetes" -k 1 -g

[1] E119  score=0.6853
    Type 2 diabetes mellitus without complications
    Excludes1 (E11): diabetes mellitus due to underlying condition (E08.-)
    ...
    Excludes1 (E11): type 1 diabetes mellitus (E10.-)
    Use additional code (E11): insulin (Z79.4)
    ...
```

Example output with `--siblings`:

```
[1] E1165  score=0.7821
    Type 2 diabetes mellitus with hyperglycemia
    Category: E11  (9 sibling(s))
      > E1165  Type 2 diabetes mellitus with hyperglycemia
        E1100  Type 2 diabetes mellitus with hyperosmolarity without nonketotic ...
        E1110  Type 2 diabetes mellitus with ketoacidosis without coma
        ...
```

---

## Data

The code set is the **CDC/NCHS ICD-10-CM FY2027 release**, effective October 1, 2026 through September 30, 2027. The ICD-10-CM hierarchy has four levels:

```
Chapter (22)  →  Section (297)  →  Category (1,921 three-char codes)  →  Code (74,880 billable codes)
```

Which release the tool uses is a setting, not a file name:

| Variable | Default | Meaning |
|---|---|---|
| `ICD10_RELEASE` | `2027` | Code-set release, a key of `RELEASES` in `src/icd10_codes/releases.py` |
| `ICD10_DATA_DIR` | `data/` in the repo | Folder holding `raw/<release>/` and `processed/<release>/` |
| `ICD10_BENCHMARK_DIR` | `benchmarks/lookup/` in the repo | Lookup benchmark case files |
| `ICD10_RESULTS_DIR` | `results/` in the repo | Where `icd10-benchmark` writes its reports |

Set them in the environment or in a `.env` file. `icd10-search` prints a warning when the release in use is past its effective dates.

`data/processed/2027/codes-enriched.parquet` joins every billable code with its category, section and chapter, and is what `KnowledgeBase` loads. `data/processed/2027/changes.md` lists the codes added, deleted and revised since the April 1, 2026 update.

## Setup

Requires Python 3.12+ and [`uv`](https://github.com/astral-sh/uv).

```bash
uv sync
```

Install pre-commit hooks (runs ruff lint + format on every commit):

```bash
uv run pre-commit install
```

## Usage

### 1. Refresh the code set (once a year)

The processed data for the current release is committed, so you only need this when CDC publishes a new release (each October, and some Aprils). Add the release to `RELEASES` in `src/icd10_codes/releases.py` with its CMS zip URLs and effective dates, then:

```bash
# Download both zips from CMS and rebuild data/raw/<release>/ and data/processed/<release>/
uv run icd10-refresh-data --release 2028 --compare-to data/raw/2027/codes.txt

# Or, with the zips already downloaded
uv run icd10-refresh-data --release 2028 \
  --descriptions-zip 2028-code-descriptions-tabular-order.zip \
  --tables-zip 2028-code-tables-tabular-index.zip \
  --compare-to data/raw/2027/codes.txt
```

It keeps the codes file, tabular XML and index XML under fixed names in `data/raw/<release>/`, writes the enriched Parquet plus `categories.csv`, `sections.csv` and `chapters.csv` to `data/processed/<release>/`, and with `--compare-to` lists the added, deleted and revised codes in `changes.md`. Then set `ICD10_RELEASE` (or `DEFAULT_RELEASE`) to the new release and run the tests, which check that every expected code in `tests/data/test_v1.json` still exists.

### 2. Load the knowledge base

`KnowledgeBase` reads the enriched Parquet for the release in `ICD10_RELEASE` (or a CSV or Parquet path you pass) into a list of `ICD10Code` dataclass instances. Each entry carries: `code`, `description`, `description_aliases` (other names from the CDC files, never repeating the description; may be empty), `category` (3-char code), and `chapter`.

```python
from icd10_codes.knowledge_base import KnowledgeBase

kb = KnowledgeBase()
print(kb.entries[0])
# ICD10Code(code='A000', description='Cholera due to Vibrio cholerae 01, biovar cholerae', ...)
```

The knowledge base can be serialised to Parquet for fast subsequent loads:

```python
from pathlib import Path
from icd10_codes.knowledge_base import KnowledgeBase

kb = KnowledgeBase()
kb.save(Path("data/processed/kb.parquet"))

# Later, load the saved copy directly
kb2 = KnowledgeBase.load_from_parquet(Path("data/processed/kb.parquet"))
```

### 3. Search with TF-IDF

#### How it works

`TfidfRetriever` (`src/icd10_codes/retriever.py`) fits a **TF-IDF vectorizer** over every code's description and its aliases (about 340,000 texts for 74,880 codes) at construction time and answers queries with **cosine similarity**. A code scores as its best-matching text, and ties go to the code whose description matches better, so each code appears once.

**Aliases** come from the CDC files (`src/icd10_codes/synonyms.py`), built into `description_aliases` by `icd10-refresh-data`:

- tabular inclusion terms, such as "high blood pressure" under I10;
- Alphabetic Index terms that name a code, as "Main term, subterm" ("Pain, abdominal, upper");
- Index terms that only say "see" another term, which take that term's codes ("HBP" style cross-references).

A term on a category or partial code (I25.1, H35.0-) goes to every billable code under it. The 300 Index terms held out for the lookup benchmark are left out.

**Vectorizer configuration:**

| Setting | Value | Reason |
|---|---|---|
| `ngram_range` | `(1, 2)` | Captures both single words and two-word phrases (e.g. "type 1", "ketoacidosis without") |
| `stop_words` | `"english"` | Removes common words (the, with, of…) that add noise |
| `token_pattern` | `r"(?u)\b(?:\w\w+\|\d)\b"` | Includes single digits so "type 1" and "type 2" tokenize differently |

At query time the query string is vectorized with the same fitted vocabulary and scored against every document using `linear_kernel` (equivalent to cosine similarity on L2-normalised vectors). Results with a score of exactly zero are dropped — only codes that share at least one token with the query are returned.

**Scoring and ranking:**

- Scores range from `0.0` (no overlap) to `1.0` (identical text).
- Results are ordered by descending score; `rank` starts at 1.
- The returned list may be shorter than `top_k` if fewer than `top_k` codes have a non-zero score.

#### Return types

```python
@dataclass
class SearchResult:
    rank: int          # 1-based position in result list
    code: str          # ICD-10-CM code, e.g. "E1165"
    description: str   # Full description text
    score: float       # Cosine similarity, rounded to 4 decimal places
    matched_text: str  # The description or alias that scored best

@dataclass
class SearchResultWithSiblings:
    rank: int
    code: str
    description: str
    score: float
    matched_text: str
    category_code: str              # First 3 chars of code, e.g. "E11"
    siblings: list[dict[str, str]]  # All codes sharing that category prefix
    # Each sibling: {"code": "E1165", "description": "..."}
```

#### Usage

```python
from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.retriever import TfidfRetriever

kb = KnowledgeBase()
retriever = TfidfRetriever(kb)

# Basic search — returns ranked SearchResult objects
results = retriever.search("type 2 diabetes with hyperglycemia", top_k=5)
for r in results:
    print(r.rank, r.code, r.description, r.score)

# Search with siblings — also returns all codes in the same 3-char category
results = retriever.search_with_siblings("chronic obstructive pulmonary disease", top_k=3)
for r in results:
    print(r.rank, r.code, r.score)
    for sib in r.siblings:
        print("  sibling:", sib["code"], sib["description"])
```

`search_with_siblings` is the primary interface: it returns the best-matching codes **plus** every sibling code sharing the same 3-character category prefix, letting the nurse verify they have chosen the correct specificity level.

#### Edge cases

| Input | Behaviour |
|---|---|
| Empty string `""` | Returns `[]` immediately (vectorizer produces an all-zero vector) |
| `top_k=0` | Returns `[]` |
| `top_k` larger than corpus | Returns at most as many results as there are codes with non-zero score |
| Query with no matching tokens | Returns `[]` |

### 4. Lookup benchmark

`icd10-benchmark` measures what the CLI is for: type a phrase, get the right code. It searches each benchmark phrase and records where the first right code lands in the top 10, then reports **hit@1**, **hit@5** and **mean reciprocal rank** (MRR, a miss counts as 0), overall, by case source, and split by whether the expected code is an "unspecified" one.

| Source | Cases | Where |
|---|---|---|
| `test_v1` | 20 | `tests/data/test_v1.json`: the integration cases, all Z and U codes |
| `lay` | 247 | `benchmarks/lookup/lay-phrases.jsonl`: everyday phrases ("high blood pressure", "pink eye"), each with the code a coder would pick, checked against the FY2027 codes |
| `index` | 300 | `benchmarks/lookup/index-terms-heldout.jsonl`: Alphabetic Index terms that name a billable code, sampled with a fixed seed, leaving out terms that are their code's own description |

```bash
uv run icd10-benchmark run              # writes results/lookup_benchmark_<timestamp>.md
uv run icd10-benchmark run -k 20        # search the top 20 instead
uv run icd10-benchmark sample-index-terms   # re-pick the held-out Index terms (after a new release)
```

Results for the TF-IDF retriever on FY2027, before and after indexing the CDC synonyms ([`results/lookup_benchmark_20261230_144158.md`](results/lookup_benchmark_20261230_144158.md), [`results/lookup_benchmark_20261230_195916.md`](results/lookup_benchmark_20261230_195916.md)):

| Cases | n | hit@1 before | hit@1 after | hit@5 before | hit@5 after | MRR before | MRR after |
|---|---|---|---|---|---|---|---|
| All | 567 | 0.307 | 0.383 | 0.503 | 0.677 | 0.391 | 0.505 |
| index | 300 | 0.307 | 0.267 | 0.507 | 0.620 | 0.391 | 0.408 |
| lay | 247 | 0.251 | 0.474 | 0.457 | 0.721 | 0.342 | 0.583 |
| test_v1 | 20 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Held-out Index terms lose some first places to sibling codes that now carry very similar Index wording (with and without ascites, for example); the English stop-word list drops "with" and "without", so the ranker can't tell those apart. Plan task 8 (better rankers) is the place to fix that.

The 20 `test_v1` cases are nearly the codes' own wording, so they score perfectly and say little; the lay and Index cases are the ones to watch. Anything that indexes Index terms as synonyms must leave out the held-out terms, or they leak into the search index and inflate the score.

### 5. Multi-label evaluation pipeline

`scripts/pipeline_v5.py` evaluates the retrieval system's ability to predict **sets** of ICD-10-CM codes for full clinical notes. It runs over the 250-document CodiEsp dev split and reports macro-averaged precision, recall, and F1.

#### How it works

The pipeline runs each document through five steps:

1. **Load** — reads the `.txt` clinical note from disk
2. **Clean** — collapses whitespace, lowercases
3. **Chunk** — splits into overlapping sliding-window sentence chunks (configurable window size and stride)
4. **Retrieve** — runs TF-IDF search on each chunk, aggregates scores across chunks, applies a vote filter and a score threshold
5. **Evaluate** — computes per-document precision/recall/F1, then macro-averages across all 250 documents

Three-character category codes are discarded throughout. Only 4–7 character billable codes appear in predictions and ground truth.

#### Running the evaluation

```bash
# From project root — takes 5–15 minutes
uv run python scripts/pipeline_v5.py
```

The script:
1. Loads the KB (74,880 codes) and builds the TF-IDF index **once**
2. Runs a **baseline** config (default parameters)
3. Runs a **27-config parameter sweep** over `window ∈ {2,3,5}`, `top_k ∈ {5,10,20}`, `threshold ∈ {0.03,0.05,0.08}` — reusing the same index throughout
4. Prints a `Best:` summary line to stdout
5. Saves a timestamped markdown report to `results/`

Console output looks like:

```
========================================================================
Multi-Label ICD-10 Retrieval - v5 Evaluation
========================================================================
Documents: 250
KB size: 74,880

Building TF-IDF index...

--- Baseline ---
Baseline                                  P=0.0371  R=0.2207  F1=0.0608

--- Parameter Sweep ---
  w=2 k=5 t=0.03                          P=0.0496  R=0.1903  F1=0.0746
  ...

Best: w=5 k=5 t=0.03  P=0.0622  R=0.1350  F1=0.0780

Results saved → results/pipeline_v5_20260227_143022.md
```

#### Markdown report

Each run writes a new file to `results/pipeline_v5_<timestamp>.md` containing:

- **Run metadata** — date/time, document count, KB size
- **Baseline table** — single row with default parameters
- **Parameter sweep table** — all 27 configs sorted by F1 descending, so the best configs float to the top
- **Best configuration** — highlighted table with the winning parameters and bolded metrics

```
results/
  pipeline_v5_20260227_143022.md   ← one file per run, timestamped
  pipeline_v5_20260227_160011.md
  ...
```

#### Tunable parameters

| Parameter | Default | Effect |
|-----------|---------|--------|
| `window` | 3 | Sentences per sliding-window chunk |
| `stride` | 2 | Step between chunk starts; `stride < window` creates overlap |
| `top_k_per_chunk` | 10 | Candidate codes retrieved per chunk |
| `min_chunk_score` | 0.04 | Per-chunk cosine score floor; hits below this are discarded |
| `min_votes` | 1 | A code must appear in ≥ this many chunks to survive |
| `aggregation` | `"max"` | How chunk scores are combined (`"max"`, `"mean"`, `"sum"`) |
| `final_threshold` | 0.04 | Aggregated score must exceed this to enter the prediction set |

## Running tests

```bash
uv run pytest
```

The test suite covers:

| File | What it tests |
|------|---------------|
| `tests/test_knowledge_base.py` | `KnowledgeBase` CSV load, `save()` / `load_from_parquet()` round-trip, entry integrity |
| `tests/test_retriever.py` | `TfidfRetriever.search()` ranking, scoring, edge cases; `search_with_siblings()` sibling correctness; integration tests against `tests/data/test_v1.json` |
| `tests/test_cli.py` | CLI output format, `--top-k` / `-k` flag, `--siblings` / `-s` flag, no-results message |
| `tests/test_parse_codiesp.py` | CodiEsp gold-label Parquet save / load round-trip |

Useful flags:

```bash
uv run pytest -v                  # verbose — shows each test name
uv run pytest -k "test_roundtrip" # run only tests matching a pattern
uv run pytest --tb=short          # shorter tracebacks
uv run pytest -x                  # stop after first failure
```

## Linting and type checking

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check src/ scripts/ examples/ tests/
```

`scripts/pipeline_v5.py` is excluded from `ty` until its `NotImplemented` branches are removed (see `[tool.ty.src]` in `pyproject.toml`).

## Continuous integration

`.github/workflows/python-checks.yml` runs on every pull request and every push to `master`:

| Job | What it checks |
|-----|----------------|
| `code-health` | Health score of each changed Python file, before and after (warn mode: reports, never fails) |
| `ruff` | `ruff check` and `ruff format --check`, with the ruff version from `uv.lock` |
| `ty-pytest` | `ty check src/ scripts/ examples/ tests/` and `pytest`, after `uv sync --locked --all-groups` |
| `zizmor` | The workflows themselves: unpinned actions, risky triggers, broad token permissions |

Every action is pinned to a full commit SHA, the token is read-only, and no workflow uses `pull_request_target`.

## Project structure

```
data/
  raw/2027/
    codes.txt            # 74,880 billable codes as CDC publishes them
    tabular.xml          # Tabular list: chapters, sections, categories, notes
    index.xml            # Alphabetic Index (source of synonyms and benchmark terms)
  processed/2027/
    codes-enriched.parquet  # Joined output used by KnowledgeBase
    categories.csv, sections.csv, chapters.csv
    coding-notes.parquet       # Excludes, code first/also, use additional code, per code
    seventh-characters.parquet # 7th-character meanings and where each list applies
    changes.md           # Codes added, deleted and revised since April 1, 2026
  test-datasets/
    codiesp/                              # CodiEsp CLEF eHealth 2020 dev split
benchmarks/
  lookup/
    lay-phrases.jsonl          # Hand-written everyday phrases and their codes
    index-terms-heldout.jsonl  # Alphabetic Index terms kept out of any synonym index
results/
  pipeline_v5_<timestamp>.md             # Evaluation reports (one per run)
  lookup_benchmark_<timestamp>.md        # Lookup benchmark reports
examples/
  tfidf-demo/            # Step-by-step TF-IDF exploration scripts
scripts/
  pipeline_v5.py         # Multi-label CodiEsp evaluation with parameter sweep (research)
  convert_cot_symp_to_json.py  # COT-SYMP Arrow files → JSON (uv run --group scripts ...)
src/
  icd10_codes/           # the installable package
    cli.py               # Typer CLI behind `icd10-search`: --top-k and --siblings flags
    knowledge_base.py    # KnowledgeBase and the ICD10Code dataclass
    retriever.py         # TfidfRetriever, SearchResult, SearchResultWithSiblings
    settings.py          # ICD10_* settings: release, data, benchmark and results folders (pydantic-settings)
    releases.py          # Known releases: effective dates and CMS download URLs
    cdc_files.py         # Parse the codes .txt, tabular XML and Index XML; enrich; diff releases
    refresh.py           # `icd10-refresh-data`: download, unpack, rebuild processed data
    synonyms.py          # description_aliases from inclusion terms and the Alphabetic Index
    guidance.py          # Coding notes and 7th-character meaning for a code (`icd10-search -g`)
    benchmark.py         # `icd10-benchmark`: hit@1, hit@5 and MRR for phrase to code
    codiesp.py           # CodiEsp dev split → gold codes per note (Parquet)
tests/
  test_cli.py            # CLI output format, flags, no-results behaviour
  test_knowledge_base.py # KnowledgeBase unit + round-trip tests
  test_parse_codiesp.py  # CodiEsp parser round-trip tests
  test_retriever.py      # Retriever unit + integration tests
  test_cdc_files.py      # Parsing the CDC codes file and tabular XML, enrich, diff
  test_refresh.py        # icd10-refresh-data on small fake CMS zips (no network)
  test_settings.py       # ICD10_RELEASE and ICD10_DATA_DIR
  test_release_data.py   # Committed release data and benchmark cases: every code present
  test_benchmark.py      # Benchmark case files, Index sampling, scoring and report
  test_synonyms.py       # Inclusion terms, Index terms, "see" references, alias build
  test_guidance.py       # Coding notes gathered from a code's category and subcategories
  data/
    test_v1.json         # Integration test cases (condition → expected_code)
    release/             # Tiny codes.txt, tabular.xml and index.xml fixtures
```

## License

The code in this repository is released under the [MIT License](LICENSE). The ICD-10-CM files in `data/raw/` are public US government data from CDC/NCHS. The CodiEsp corpus in `data/test-datasets/codiesp/` keeps its own CC BY 4.0 license.
