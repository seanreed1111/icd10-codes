# icd10-codes

A tool for looking up ICD-10-CM diagnosis codes by natural-language condition description, designed for nurses and clinical staff. Given a condition (e.g., "acute respiratory failure"), it returns the best matching code along with its category description and sibling codes so the user can confirm the correct level of specificity.

## CLI quick start

After running `uv sync` and building the enriched dataset (see [Setup](#setup) and [Usage](#usage) below), search from the terminal:

```bash
# Basic search — returns the top 5 matches, ranked by BM25 score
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

[1] I10  score=8.0655
    Essential (primary) hypertension
    matched: "high blood pressure"

[2] R030  score=7.3124
    Elevated blood-pressure reading, without diagnosis of hypertension
    matched: "Blood, pressure, high, borderline"
```

Add `--guidance` (`-g`) to see each result's coding instructions from the tabular list: Excludes1 (never code together), Excludes2 (may code alongside), Code first, Code also, Use additional code, and what its 7th character means. Each note names the category or subcategory it comes from; chapter and section notes are not shown.

```
$ uv run icd10-search "type 2 diabetes" -k 1 -g

[1] E119  score=6.322
    Type 2 diabetes mellitus without complications
    Excludes1 (E11): diabetes mellitus due to underlying condition (E08.-)
    ...
    Excludes1 (E11): type 1 diabetes mellitus (E10.-)
    Use additional code (E11): insulin (Z79.4)
    ...
```

Example output with `--siblings`:

```
[1] E1165  score=9.9687
    Type 2 diabetes mellitus with hyperglycemia
    Category: E11  (87 sibling(s))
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
| `ICD10_SEARCH_USES_TFIDF` | `false` | `true` searches with TF-IDF instead of BM25 |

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

### 3. Search

#### How it works

Search indexes one text per code description and per alias (about 340,000 texts for 74,880 codes). A code scores as its best-matching text, ties go to the code whose description matches better, and each result says which text matched. Two retrievers share that behaviour behind the `Retriever` Protocol in `src/icd10_codes/retriever.py`:

| Retriever | Used when | How it scores |
|---|---|---|
| `Bm25Retriever` | by default | BM25 with bm25s 0.3.18 (Lucene variant, k1=1.5, b=0.75) over single words. Stop words are the English list minus "with", "without", "not", "no" and "nor", which change a code's meaning ("with ascites" vs "without ascites") |
| `TfidfRetriever` | `ICD10_SEARCH_USES_TFIDF=true` | TF-IDF over word 1- and 2-grams with English stop words, scored by cosine similarity (0 to 1) |

Both keep single digits as words, so "type 1" and "type 2" differ.

**General code first:** codes scoring within 5% of the best are ordered so that a phrase with no detail gets the general code. First comes the code whose description adds the fewest words the query didn't ask for (words that say there is no detail, such as "unspecified", "NOS" and "without complications", don't count); then an "unspecified" code whose description holds every query word; then the description's own score. So "appendicitis" now finds K37 (unspecified appendicitis) first, while "moderate persistent asthma" still finds J45.40. BM25 scores have no fixed upper bound; only their order matters. Codes that share no word with the query are left out, so a result list can be shorter than `top_k`.

**CDC Index default first:** coders look a term up in the CDC Alphabetic Index and take the code it gives, so search does too (`src/icd10_codes/index_defaults.py`). When a query's words match an Index term exactly (ignoring case, commas, word order, a plural "s" and joining words like "of"), that term's code goes first and the rest keep their order. "asthma" finds J45.909 (the Index's "Asthma, asthmatic"), "appendicitis" K37, "cholelithiasis" K80.20 (by following "see Calculus, gallbladder"), "pink eye" H10.029. A main term is also matched by its first word ("Asthma" for "Asthma, asthmatic"); "see" references are followed up to three steps; a partial code becomes its one "unspecified" billable child (H10.02- gives H10.029), and a term whose code has no single such child is skipped, as is a key that leads to two codes. `icd10-refresh-data` writes the map (72,089 keys) to `index-defaults.parquet`, leaving out the benchmark's held-out Index terms. The result's `matched:` line says "(CDC Index default)". Terms with no code of their own, such as "Gallstone" or "Sore, throat", give no default.

**Aliases** come from the CDC files (`src/icd10_codes/synonyms.py`), built into `description_aliases` by `icd10-refresh-data`:

- tabular inclusion terms, such as "high blood pressure" under I10;
- Alphabetic Index terms that name a code, as "Main term, subterm" ("Pain, abdominal, upper");
- Index terms that only say "see" another term, which take that term's codes ("HBP" style cross-references).

A term on a category or partial code (I25.1, H35.0-) goes to every billable code under it. The 300 Index terms held out for the lookup benchmark are left out.

**Typos:** before searching, a query word the index doesn't know is replaced by an index word one edit away (a letter added, dropped or changed, or two neighbouring letters swapped), using rapidfuzz 4.0.1. Words under 5 letters, stop words and words that start an index word ("strep") are left alone. When several words are one edit away, it prefers the plural or singular form, then a word with the same letters (two letters swapped: "thorat" becomes "throat", not "thorax"), then the word found in more index texts. `icd10-search` says when it corrected the query:

```
$ uv run icd10-search "strep thorat" -k 1
Searched for "strep throat" (corrected from "strep thorat")
...
```

**Saved index:** the first search after a data change builds the index (about 7 s for BM25) and saves it to `data/processed/<release>/index/<retriever>/`: BM25 as bm25s's JSON and `.npy` files, TF-IDF as a sparse `.npz` matrix, a vocabulary JSON and IDF weights. Nothing is pickled. Later runs load it in about half a second. A `meta.json` records the SHA-256 of `codes-enriched.parquet` and the retriever version, and the index rebuilds when either changes (`src/icd10_codes/index_cache.py`). The folder is git-ignored.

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
from icd10_codes.index_cache import load_retriever

retriever = load_retriever()  # BM25, or TF-IDF with ICD10_SEARCH_USES_TFIDF=true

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
| `lay` | 247 | `benchmarks/lookup/lay-phrases.jsonl`: everyday phrases ("high blood pressure", "pink eye"), each with the code a coder would pick, checked against the FY2027 codes and, where an Alphabetic Index term has the phrase's exact words, against the Index's default |
| `index` | 300 | `benchmarks/lookup/index-terms-heldout.jsonl`: Alphabetic Index terms that name a billable code, sampled with a fixed seed, leaving out terms that are their code's own description |

```bash
uv run icd10-benchmark run              # writes results/lookup_benchmark_<timestamp>.md
uv run icd10-benchmark run -k 20        # search the top 20 instead
uv run icd10-benchmark sample-index-terms   # re-pick the held-out Index terms (after a new release)
```

A fourth source, `typo`, is made on the fly: each lay phrase with two letters swapped in its longest word (195 phrases; phrases whose longest word is short or has a double letter there are skipped).

Results on FY2027 as the search improved (hit@1 / hit@5 / MRR):

| Cases | TF-IDF, descriptions only | + CDC synonyms | BM25 + typo fixes | + general code first | + CDC Index default first (now) |
|---|---|---|---|---|---|
| All (without typo cases) | 0.307 / 0.503 / 0.391 | 0.383 / 0.677 / 0.505 | 0.497 / 0.751 / 0.603 | 0.547 / 0.760 / 0.635 | 0.600 / 0.778 / 0.673 |
| index | 0.307 / 0.507 / 0.391 | 0.267 / 0.620 / 0.408 | 0.477 / 0.753 / 0.589 | 0.493 / 0.750 / 0.598 | 0.493 / 0.750 / 0.598 |
| lay | 0.251 / 0.457 / 0.342 | 0.474 / 0.721 / 0.583 | 0.482 / 0.729 / 0.589 | 0.575 / 0.753 / 0.650 | 0.696 / 0.794 / 0.738 |
| typo | | | 0.482 / 0.718 / 0.585 | 0.585 / 0.754 / 0.657 | 0.708 / 0.795 / 0.747 |
| test_v1 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |

The last column is scored on the corrected lay answers (below). On the old answers the same search scores lay 0.656 / 0.765 / 0.702, and the general-code search scores 0.607 / 0.777 / 0.680 on the corrected ones, so about two-thirds of the last step is the ranking and one-third the corrected answers.

Reports: [`results/lookup_benchmark_20261230_144158.md`](results/lookup_benchmark_20261230_144158.md), [`results/lookup_benchmark_20261230_195916.md`](results/lookup_benchmark_20261230_195916.md), [`results/lookup_benchmark_20270101_011349.md`](results/lookup_benchmark_20270101_011349.md) (BM25) [`results/lookup_benchmark_20270101_043524.md`](results/lookup_benchmark_20270101_043524.md) (general code first), [`results/lookup_benchmark_20270101_052815.md`](results/lookup_benchmark_20270101_052815.md) (Index default, old answers) and [`results/lookup_benchmark_20270101_052957.md`](results/lookup_benchmark_20270101_052957.md) (now). BM25 searches in about 3 ms per query against 41 ms for TF-IDF.

BM25's own gain was on specific codes: hit@1 for cases expecting a specific code rose from 0.396 to 0.563, while cases expecting an "unspecified" code stayed near 0.37. The general-code rule then lifts those "unspecified" cases to 0.495 on purpose, with specific codes at 0.574.

**How the general-code rule was chosen:** I split the 247 lay phrases in half with a fixed seed (7), compared rules on one half only, and kept the rule that scored well there without lowering Index terms. On the held-out half, lay hit@1 went from 0.508 to 0.573 (hit@5 0.734 to 0.758). Index terms served as a guard, so they aren't a clean held-out set for this rule. The lay phrases and their answers were written without a clinical check.

**Lay answers checked against the Index:** 149 of the 247 lay phrases have the exact words of an Alphabetic Index term. For 137 the lay answer was already the Index's default. Ten were changed to the Index's default: appendicitis K35.80 to K37, pink eye H10.30 to H10.029 (the Index sends it to H10.02-, mucopurulent conjunctivitis), kidney infection N12 to N15.9, depression F32.9 to F32.A, osteoarthritis of the knee M17.10 to M17.9, plantar fasciitis M72.2 to M67.A09, bunion M20.10 to M21.619, tuberculosis A15.0 to A15.9, ringworm B35.4 to B35.9 and runny nose J34.89 to R09.89. Where the Index gives a partial code, the answer is its "unspecified" child (unspecified eye or foot). Two were left as they were, because the everyday word usually means the Index's narrower subterm: "anorexia" stays F50.00 (the Index's "Anorexia" is R63.0, loss of appetite; "Anorexia, nervosa" is F50.00) and "bedwetting" stays N39.44 (the Index sends it to "Enuresis", R32; "Enuresis, nocturnal" is N39.44). Search gives the Index's R63.0 and R32 first, as it did before this change, so both miss at rank 1. The other 98 phrases match no Index term word for word and were left unchecked.

**How the Index default was checked:** it changes nothing for the held-out Index terms (0.493 before and after), because their keys are left out of the map. On the held-out half of the lay phrases (seed 7) it lifts hit@1 from 0.573 to 0.653 on the old answers and from 0.613 to 0.710 on the corrected ones; the other half moves about the same (0.577 to 0.659, 0.602 to 0.683). No lay phrase that the general-code search got right at rank 1 is lost against the old answers.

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
| `tests/test_retriever.py` | Both retrievers: ranking, edge cases, aliases, typos, with/without, save and load; `search_with_siblings()`; integration tests against `tests/data/test_v1.json` |
| `tests/test_index_defaults.py` | Index default codes: term keys, "see" references, partial codes, ambiguous and held-out terms; the default goes first in search |
| `tests/test_index_cache.py` | Saved index: built once, reused, rebuilt when the data or the index breaks |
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
    index-defaults.parquet     # The CDC Index's default code for each term's words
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
    retriever.py         # Retriever Protocol, Bm25Retriever, TfidfRetriever, typo correction
    index_cache.py       # load_retriever: build once, save, reload until the data changes
    settings.py          # ICD10_* settings: release, data, benchmark and results folders (pydantic-settings)
    releases.py          # Known releases: effective dates and CMS download URLs
    cdc_files.py         # Parse the codes .txt, tabular XML and Index XML; enrich; diff releases
    refresh.py           # `icd10-refresh-data`: download, unpack, rebuild processed data
    synonyms.py          # description_aliases from inclusion terms and the Alphabetic Index
    index_defaults.py    # The Alphabetic Index's default code per term, put first in search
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
