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

# See the closest codes even when the search says "no good match"
uv run icd10-search "spider plant" --closest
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
| `ICD10_RESULTS_DIR` | `results/` in the repo | Where `icd10-benchmark` and `icd10-note-eval` write their reports |
| `ICD10_SEARCH_USES_TFIDF` | `false` | `true` searches with TF-IDF instead of BM25 |
| `ICD10_CODIESP_ZIP` | `data/test-datasets/codiesp/codiesp-gold.zip` | CodiEsp gold zip kept in git |
| `ICD10_CODIESP_DIR` | `data/test-datasets/codiesp/gold/final_dataset_v4_to_publish/` | Where `icd10-note-eval` unpacks the zip (git-ignored): `train/`, `dev/` and `test/` |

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

It keeps the codes file, the tabular XML, the index XML and the Index's neoplasm and drug tables under fixed names in `data/raw/<release>/`, writes the enriched Parquet, the search tables (`index-defaults.parquet`, `index-words.parquet`, `family-history.parquet`) and `categories.csv`, `sections.csv` and `chapters.csv` to `data/processed/<release>/`, and with `--compare-to` lists the added, deleted and revised codes in `changes.md`. Then set `ICD10_RELEASE` (or `DEFAULT_RELEASE`) to the new release and run the tests, which check that every expected code in `tests/data/test_v1.json` still exists.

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

**Codes that need a word that says so:** some codes only fit a query that says so, so without such a word their score is multiplied by 0.8. Pregnancy codes (chapter 15, O) and newborn codes (chapter 16, P) need a word like "pregnancy", "postpartum" or "newborn", so "deep vein thrombosis" finds I82.409 before O87.1 (postpartum). Codes for a later encounter ("subsequent encounter", "sequela") need a word like "sequela" or "healing", since the initial encounter is the default, and open-fracture codes need "open", since ICD-10-CM codes a fracture not called open or closed as closed. Codes for an assault, self-harm or an undetermined intent need a word that says so, since an injury with no intent given is coded as an accident ("bee sting" finds T63.441A, not the assault code T63.443A), and so do codes for a cancer in remission or relapse. A code whose description says "without" a word the query asks for ("Calculus of gallbladder without cholecystitis" for "cholelithiasis with cholecystitis"), or "with" one the query rules out, gets the same 0.8 and goes after the codes that don't contradict the query when they nearly tie. So do secondary-cancer codes without a word like "metastatic", and family-history and personal-history codes without "family" or "history", so "kidney cancer" finds C64.9 and not Z80.51.

**CDC Index default first:** coders look a term up in the CDC Alphabetic Index and take the code it gives, so search does too (`src/icd10_codes/index_defaults.py`). When a query's words match an Index term exactly (ignoring case, commas, word order, plurals, and joining words like "of" and "my"), that term's code goes first and the rest keep their order. "asthma" finds J45.909 (the Index's "Asthma, asthmatic"), "appendicitis" K37, "cholelithiasis" K80.20 (by following "see Calculus, gallbladder"), "pink eye" H10.029. A main term is also matched by its first word ("Asthma" for "Asthma, asthmatic"); a partial code becomes the one billable code under it that adds no detail: the initial encounter and closed fracture where those apply, then the code that says "unspecified" most often (H10.02- gives H10.029, S72.00- gives S72.009A). A term whose code has no single such child is skipped, as is a key that leads to two codes. The Index marks some words as optional, in parentheses ("Infection, urinary (tract)"); each of those gives one more key, so "urinary tract infection" finds N39.0 too, but such a key never replaces or blocks a key made from a term's own words. `icd10-refresh-data` writes the map (408,399 keys) to `index-defaults.parquet`, leaving out the benchmark's held-out Index terms. The result's `matched:` line says "(CDC Index default)". Terms with no code and no usable reference, such as "Gallstone", give no default. The words as typed are tried first, then the query after typo fixes and the everyday word list, then the query reworded as the Index does (below).

Three more sources fill gaps in that map, and never replace one of the Index's own keys: the tabular list's inclusion terms ("Snapping knee", under M23.8, gives M23.8X9), the neoplasm table (next paragraph) and the Table of Drugs and Chemicals. An Index reference doesn't apply when a code has the query as its exact description: the Index sends "Urgency, hypertensive" to hypertension, but "hypertensive urgency" finds I16.0, which is called just that.

**Cancers, tumors, poisonings and overdoses:** the Index keeps these in two tables of its own. The neoplasm table gives each body site six codes, one for each behavior (malignant, secondary, in situ, benign, uncertain, unspecified), so "throat cancer" finds C14.0 and "brain tumor" D49.6, neoplasm of unspecified behavior, since "tumor" alone doesn't say malignant or benign. The drug table gives the poisoning code for about 7,300 substances and uses: "opioid overdose" finds T40.2X1A and "lead poisoning" T56.0X1A. Only its accidental column is used, the default when nothing says it was on purpose; brand names it doesn't list mostly miss ("Tylenol" is in the everyday word list). The table also lists animals, with "bite" or "sting" as an optional word, so "spider bite" finds T63.391A and "wasp sting" T63.461A without the word "poisoning".

**Rewording as the Index does:** some Index terms only say where to look instead: "Ache" says "see Pain", "Cut" says "see also Laceration", "Tumor" says "see also Neoplasm, unspecified behavior". When no term matches a query as it stands, those words are swapped for the ones they point to, so "stomach ache" is looked up as "stomach pain" (R10.9) and "cut finger" as "laceration finger" (S61.219A). Then a word is tried in its other forms from the Index's titles, so "testicular cancer" is looked up as cancer of the testis (C62.90). A main term's "-ed" form counts as one ("sprained wrist" is "Sprain, wrist", S63.509A). "Cervical" is left out of that, since it can be the neck. Then a word is split in two, or two are joined, when that gives an Index term: "broken collarbone" is "Fracture, collar bone" (S42.009A), and "bed wetting" is "Bedwetting". Queries of more than 8 words aren't reworded. A syndrome, or a disease named after someone, is also found without that word: "dry eyes" (H04.129), "Alzheimer's" (G30.9). `icd10-refresh-data` writes both lists to `index-words.parquet`.

**Following the Index's references:** many everyday words are in the Index only as a pointer, in the Index's own shorthand (`src/icd10_codes/index_references.py`). "Attack, heart" says "see infarct, myocardium", and the code is under "Infarct, infarction" > "myocardium, myocardial". A reference is matched level by level against any form of each title's word, and followed until it reaches a code: "heart attack" finds I21.9, "broken hip" S72.009A (through "Fracture, femur, neck"), "bedsore" L89.90 ("see Ulcer, pressure, by site"). "Fracture" alone means "Fracture, traumatic", not pathological. Some terms have only a "see also" ("Flat, foot", which leads to M21.40); those are used last, since a "see also" is a suggestion rather than an instruction. When the target has a subterm for what the referring term was about, the reference goes on to it: "Pain, foot" says "see Pain, limb, lower", which lists "foot", so "foot pain" finds M79.673. Of the Index's 13,195 terms with a reference and no code of their own, 10,055 reach a code. The rest point to wording the Index doesn't use as a title, to a term split further with no code of its own, to "condition", or to the drug table.

**Hyphens:** a query word the index doesn't know gets a hyphen when the code set writes it with one, so "preeclampsia" becomes "pre-eclampsia" (O14.90) and "posttraumatic" "post-traumatic".

**Family history:** ICD-10-CM's family-history codes (Z80 to Z84) cover ranges of conditions, and the tabular list states them: under Z82.4, "Conditions classifiable to I00-I5A, I65-I99". So "family history of hypertension" looks up "hypertension" on its own (I10) and puts first the family-history code whose range holds it, Z82.49 (`src/icd10_codes/family_history.py`; `icd10-refresh-data` writes each code's family-history code to `family-history.parquet`). An Index term for the whole phrase ("History, family, diabetes mellitus") still wins. A condition no range covers, such as pre-eclampsia, gets Z84.89, other specified conditions. The result is only as good as the lookup of the condition itself.

**Everyday words and abbreviations:** before searching, typos are fixed and then 148 everyday words and abbreviations are rewritten into the words the code set uses (`src/icd10_codes/lay_terms.py`): "COPD" becomes "chronic obstructive pulmonary disease" (J44.9), "gallstones" "cholelithiasis" (K80.20, through the CDC Index default), "strep throat" "streptococcal pharyngitis" (J02.0), "sore throat" "pharyngitis" (J02.9). A match is a whole word or phrase, longest first, so "stomach flu" becomes "intestinal flu" rather than "stomach influenza". Nine more entries are rewritten only when they are the whole query: "cavity" is tooth decay, but "nasal cavity polyp" isn't, and "smoking" is nicotine dependence, but "passive smoking" isn't. Typo correction leaves every listed word alone, so "hurts" becomes "pain" and not "hurst". Abbreviations with two common meanings ("MS", "PE", "ED", "CP") are left out. An alias that holds a listed word is also indexed in its rewritten form ("Cancer, breast" and "malignant neoplasm, breast"), so rewriting a query doesn't lose it. `icd10-search` shows the rewritten query on its "Searched for" line.

The list was written by hand from general knowledge of common clinical abbreviations and lay names, not generated from the benchmark. But I had read the benchmark's everyday phrases, 63 of the 247 contain a listed word, "flu shot" and "flu vaccine" were added after "flu shot" got worse, and "morning sickness", "lower back pain", "ingrown", "toenail", "dog bite", "cold sore", "blood clot in leg" and others were added because phrases with them missed. So the everyday score below is not a fair test of the list. See "How the last round was checked" for what is. "Morning sickness" is also a judgment call: the Index has no such term, and the list sends it to hyperemesis gravidarum, mild (O21.0), not vomiting of pregnancy, unspecified (O21.9).

**No good match:** a search always has a closest code, even when only a stray word fits: "spider plant" shares "spider" with Marfan syndrome (the Index has "Spider, fingers"). So `icd10-search` and the demo page say "No good match" instead of showing such a code as the answer. `icd10-search --closest`, or a switch on the demo page, shows the closest codes anyway.

The first result is a good match when it is the CDC Index's own code for the phrase, or when the words of the query that it holds carry at least 55% of the query's weight. A word weighs more the rarer it is in the index (its IDF), and a word the index doesn't know weighs the most; singular and plural, or words with the same first five letters ("dizzy", "dizziness"), count as the same. A family-history code is as good as the match for the condition itself. Every retriever has this check as `is_good_match(query, top)`; `search` itself still returns the closest codes, so code that calls it decides. What it costs is under "How the last round was checked".

**Aliases** come from the CDC files (`src/icd10_codes/synonyms.py`), built into `description_aliases` by `icd10-refresh-data`:

- tabular inclusion terms, such as "high blood pressure" under I10;
- Alphabetic Index terms that name a code, as "Main term, subterm" ("Pain, abdominal, upper");
- Index terms that only say "see" another term, which take that term's codes ("HBP" style cross-references).

A term on a category or partial code (I25.1, H35.0-) goes to every billable code under it. The 300 Index terms held out for the lookup benchmark are left out.

**Typos:** before searching, a query word the index doesn't know is replaced by its singular ("allergies" by "allergy") or by an index word one edit away (a letter added, dropped or changed, or two neighbouring letters swapped), using rapidfuzz 4.0.1. Words under 5 letters, stop words and words that start an index word ("strep") are left alone. When several words are one edit away, it prefers the plural or singular form, then a word with the same letters (two letters swapped: "thorat" becomes "throat", not "thorax"), then the word found in more index texts. `icd10-search` says when it corrected the query:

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
| Only a stray word matches | Returns the closest codes; `is_good_match(query, results[0])` is `False` |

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

| Cases | TF-IDF, descriptions only | + CDC synonyms | BM25 + typo fixes | + general code first | + CDC Index default first | + everyday word list and context rules | + Index references and family history | + neoplasm and drug tables, rewording | + bites, split words, longer word list (now) |
|---|---|---|---|---|---|---|---|---|---|
| All (without typo cases) | 0.307 / 0.503 / 0.391 | 0.383 / 0.677 / 0.505 | 0.497 / 0.751 / 0.603 | 0.547 / 0.760 / 0.635 | 0.600 / 0.778 / 0.673 | 0.649 / 0.811 / 0.717 | 0.677 / 0.831 / 0.740 | 0.704 / 0.843 / 0.760 | 0.727 / 0.855 / 0.780 |
| index | 0.307 / 0.507 / 0.391 | 0.267 / 0.620 / 0.408 | 0.477 / 0.753 / 0.589 | 0.493 / 0.750 / 0.598 | 0.493 / 0.750 / 0.598 | 0.500 / 0.753 / 0.604 | 0.500 / 0.753 / 0.604 | 0.520 / 0.760 / 0.618 | 0.530 / 0.760 / 0.624 |
| lay | 0.251 / 0.457 / 0.342 | 0.474 / 0.721 / 0.583 | 0.482 / 0.729 / 0.589 | 0.575 / 0.753 / 0.650 | 0.696 / 0.794 / 0.738 | 0.802 / 0.866 / 0.830 * | 0.866 / 0.911 / 0.883 * | 0.903 / 0.931 / 0.914 * | 0.943 / 0.960 / 0.951 * |
| typo | | | 0.482 / 0.718 / 0.585 | 0.585 / 0.754 / 0.657 | 0.708 / 0.795 / 0.747 | 0.805 / 0.851 / 0.828 * | 0.867 / 0.892 / 0.876 * | 0.892 / 0.908 / 0.900 * | 0.897 / 0.913 / 0.906 * |
| test_v1 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |

\* Not a fair test of the word list: see "Everyday words and abbreviations" above. The last five columns are scored on the corrected lay answers (below). On the old answers the Index-default search scores lay 0.656 / 0.765 / 0.702, and the general-code search scores 0.607 / 0.777 / 0.680 on the corrected ones, so about two-thirds of the Index-default step is the ranking and one-third the corrected answers.

Reports: [`results/lookup_benchmark_20261230_144158.md`](results/lookup_benchmark_20261230_144158.md), [`results/lookup_benchmark_20261230_195916.md`](results/lookup_benchmark_20261230_195916.md), [`results/lookup_benchmark_20270101_011349.md`](results/lookup_benchmark_20270101_011349.md) (BM25) [`results/lookup_benchmark_20270101_043524.md`](results/lookup_benchmark_20270101_043524.md) (general code first), [`results/lookup_benchmark_20270101_052815.md`](results/lookup_benchmark_20270101_052815.md) (Index default, old answers), [`results/lookup_benchmark_20270101_052957.md`](results/lookup_benchmark_20270101_052957.md) (Index default), [`results/lookup_benchmark_20270102_010917.md`](results/lookup_benchmark_20270102_010917.md) (everyday word list), [`results/lookup_benchmark_20270102_035513.md`](results/lookup_benchmark_20270102_035513.md) (Index references and family history), [`results/lookup_benchmark_20270102_045525.md`](results/lookup_benchmark_20270102_045525.md) (neoplasm and drug tables) and [`results/lookup_benchmark_20270102_130426.md`](results/lookup_benchmark_20270102_130426.md) (now). BM25 searches in about 5 ms per query against 41 ms for TF-IDF.

BM25's own gain was on specific codes: hit@1 for cases expecting a specific code rose from 0.396 to 0.563, while cases expecting an "unspecified" code stayed near 0.37. The general-code rule then lifts those "unspecified" cases to 0.495 on purpose, with specific codes at 0.574.

**How the general-code rule was chosen:** I split the 247 lay phrases in half with a fixed seed (7), compared rules on one half only, and kept the rule that scored well there without lowering Index terms. On the held-out half, lay hit@1 went from 0.508 to 0.573 (hit@5 0.734 to 0.758). Index terms served as a guard, so they aren't a clean held-out set for this rule. The lay phrases and their answers were written without a clinical check.

**Lay answers checked against the Index:** 149 of the 247 lay phrases have the exact words of an Alphabetic Index term. For 137 the lay answer was already the Index's default. Ten were changed to the Index's default: appendicitis K35.80 to K37, pink eye H10.30 to H10.029 (the Index sends it to H10.02-, mucopurulent conjunctivitis), kidney infection N12 to N15.9, depression F32.9 to F32.A, osteoarthritis of the knee M17.10 to M17.9, plantar fasciitis M72.2 to M67.A09, bunion M20.10 to M21.619, tuberculosis A15.0 to A15.9, ringworm B35.4 to B35.9 and runny nose J34.89 to R09.89. Where the Index gives a partial code, the answer is its "unspecified" child (unspecified eye or foot). Two were left as they were, because the everyday word usually means the Index's narrower subterm: "anorexia" stays F50.00 (the Index's "Anorexia" is R63.0, loss of appetite; "Anorexia, nervosa" is F50.00) and "bedwetting" stays N39.44 (the Index sends it to "Enuresis", R32; "Enuresis, nocturnal" is N39.44). Search gives the Index's R63.0 and R32 first, as it did before this change, so both miss at rank 1. The other 98 phrases match no Index term word for word and were left unchecked.

**How the Index default was checked:** it changes nothing for the held-out Index terms (0.493 before and after), because their keys are left out of the map. On the held-out half of the lay phrases (seed 7) it lifts hit@1 from 0.573 to 0.653 on the old answers and from 0.613 to 0.710 on the corrected ones; the other half moves about the same (0.577 to 0.659, 0.602 to 0.683). No lay phrase that the general-code search got right at rank 1 is lost against the old answers.

**How the references and family history were checked:** five of the phrases this step set out to fix are benchmark phrases ("heart attack", "broken hip", "flat feet", "preeclampsia", "morning sickness"), so the everyday score would rise from those alone. The fairer figures, before and after:

| Check | Cases | hit@1 before | hit@1 after |
|---|---|---|---|
| Everyday phrases with no listed word, without the ones this step set out to fix | 197 | 0.822 | 0.853 |
| Held-out Index terms | 300 | 0.500 | 0.500 |
| New everyday phrases, not in the repo | 170 | 0.665 | 0.765 |
| New "family history of ..." phrases, not in the repo | 50 | 0.440 | 0.960 |
| Tabular inclusion terms (a sample; search already indexes them, so this only shows what got worse) | 4,000 | 0.972 | 0.971 |

The new phrases and their answers were written by an AI model that hadn't seen the code, the word list or the benchmark (it knew which phrases were being fixed and left them out); no coder checked them. No phrase in either new set, and no benchmark phrase, lost its first place with BM25. Of the 4,000 inclusion terms, 12 lost their code from first place, mostly where the Index points a shorter wording somewhere else ("Adenitis" to I88.9, "Snapping knee" to M23.90), and 5 gained it. With `ICD10_SEARCH_USES_TFIDF=true`, lay hit@1 goes from 0.781 to 0.842 and Index terms from 0.283 to 0.280.

**How the neoplasm and drug tables were checked:** the neoplasm and drug tables, the inclusion terms and the rewording were added to fix 16 phrases ("cervical cancer", "brain tumor", "lower back pain", "opioid overdose", "dog bite" and the like), four of them benchmark phrases. The fairer figures, before and after:

| Check | Cases | hit@1 before | hit@1 after |
|---|---|---|---|
| A second set of new everyday phrases, not in the repo | 240 | 0.629 | 0.762 |
| Held-out Index terms | 300 | 0.500 | 0.520 |
| Everyday phrases with no listed word, without the ones this step set out to fix | 194 | 0.876 | 0.887 |
| The first set of new phrases, whose misses were read during this step, so no longer a fair test | 220 | 0.809 | 0.891 |
| Tabular inclusion terms (now keys themselves, so this only shows what got worse) | 4,000 | 0.971 | 0.992 |

The second set was written the same way as the first, by an AI model that hadn't seen the code, and no coder checked it; its misses were never read, only its totals. No phrase in either set and no benchmark phrase lost its first place with BM25. Two of the 4,000 inclusion terms did: "Thrombotic infarction" and "Benign neoplasm of cartilage", which the neoplasm table sends to bone (D16.9). With `ICD10_SEARCH_USES_TFIDF=true`, lay hit@1 goes from 0.842 to 0.887 and Index terms from 0.280 to 0.340.

**How the last round was checked:** it set out to fix 18 phrases ("spider bite", "dry eyes", "sprained wrist", "cold sore" and the like) and to stop showing a code when only a stray word fits. Two new sets of phrases were written by an AI model for it, with no coder checking them: 250 to learn from, whose misses were read, and 200 to test on, whose misses were never read. The 200 are wordier than the earlier sets ("waking up sweating at night") and much harder.

| First code right | Cases | hit@1 before | hit@1 after |
|---|---|---|---|
| The 200 new test phrases | 200 | 0.475 | 0.525 |
| The 240 from the step before, misses still never read | 240 | 0.762 | 0.842 |
| Held-out Index terms | 300 | 0.520 | 0.530 |
| Everyday benchmark phrases with no listed word, without the ones this step set out to fix | 183 | 0.934 | 0.940 |
| The 250 phrases to learn from (not a fair test) | 250 | 0.504 | 0.648 |
| Tabular inclusion terms | 4,000 | 0.992 | 0.992 |

No phrase in any of these sets lost its first place with BM25. With `ICD10_SEARCH_USES_TFIDF=true`, lay hit@1 goes from 0.887 to 0.923 (one phrase lost) and Index terms from 0.340 to 0.350.

The 55% limit for a good match was chosen on the everyday benchmark, the first set of new phrases and the 250. What it does on the others:

| First result | Right, shown | Right, hidden | Wrong, shown | Wrong, hidden |
|---|---|---|---|---|
| The 200 new test phrases | 91 | 14 | 31 | 56 |
| The 240 from the step before | 201 | 1 | 22 | 15 |
| Held-out Index terms | 154 | 5 | 120 | 16 |

So on the hardest set it hides about two in three wrong answers, and about one in eight right ones, which `--closest` brings back. Of 60 phrases with no fitting code at all ("none" cases written with the 200), 45 got a code before and 11 do now.

Still wrong: "labor pain" finds R52 (pain, unspecified), because the Index has no term for it and "Labor" only says "see Delivery". "Fibroids" finds D21.9, where the Index sends the word on its own, though most people mean fibroids of the uterus (D25.9).

The 20 `test_v1` cases are nearly the codes' own wording, so they score perfectly and say little; the lay and Index cases are the ones to watch. Anything that indexes Index terms as synonyms must leave out the held-out terms, or they leak into the search index and inflate the score.

### 5. Note-coding evaluation (research)

`icd10-note-eval` asks a harder question than the lookup benchmark: given a whole clinical note, can search find every diagnosis code a coder gave it? It uses the English notes of the CodiEsp benchmark (CLEF eHealth 2020, CC BY 4.0) and their gold diagnosis codes (`trainD.tsv`, `devD.tsv`).

```bash
uv run icd10-note-eval unpack   # once: unpacks codiesp-gold.zip (7,512 files) into a git-ignored folder
uv run icd10-note-eval run      # about 8 minutes with BM25; writes results/note_eval_<timestamp>.md
```

Only the 11 MB zip is kept in git; `run` unpacks it itself if `unpack` hasn't been run.

**How it predicts:** each note is split into overlapping windows of sentences, plus the whole note as one more window. Every window is searched with the same retriever `icd10-search` uses (BM25 with the CDC Index default, or TF-IDF), and a code is predicted when it is in a window's top `top_k`, turns up in at least `votes` windows, and its best (`max`) or total (`sum`) score reaches `threshold`.

**How it is scored:** those five settings are tuned on the train split (500 notes; 336 combinations for BM25, 288 for TF-IDF) and the best is scored once on the dev split (250 notes); the test split is never read. The report gives micro scores (counts summed over all notes) and macro scores (the mean over notes), for two views of the gold codes:

- **billable gold codes**, the main score. Billable 3-character codes such as I10 count (291 of the 2,677 dev gold codes);
- **all gold codes, prefix match**: 223 dev gold codes aren't billable in FY2027, mostly codes the CDC has split since 2018 (M54.5 is now M54.50 to M54.59), 7th-character codes written without their last character (W19.XXX) and 28 category headers (R51). Here a predicted code under the gold code counts as a hit.

Results on dev (FY2027; reports [`results/note_eval_20270102_050642.md`](results/note_eval_20270102_050642.md) for BM25 and [`results/note_eval_20270102_052651.md`](results/note_eval_20270102_052651.md) for TF-IDF, run with `ICD10_SEARCH_USES_TFIDF=true`):

| Retriever | Settings chosen on train | Micro P | Micro R | Micro F1 | Macro F1 | Codes per note |
|---|---|---|---|---|---|---|
| BM25 + Index default | 1-sentence windows, top 1, threshold 5 | 0.112 | 0.160 | 0.132 | 0.128 | 14.1 |
| TF-IDF | 1-sentence windows, top 3, threshold 0.3 | 0.124 | 0.244 | 0.165 | 0.157 | 19.3 |

In the prefix view, which also counts the 223 gold codes that aren't billable in FY2027, micro F1 is 0.139 for BM25 and 0.174 for TF-IDF.

TF-IDF's dev score fell from 0.176 to 0.165 with the latest search changes, because of the tuning rather than the search. Two settings nearly tie on train (0.178 each), and the winner changed from one code per sentence to three, which does worse on dev. With the settings held fixed, the new search scores slightly higher on dev: 0.176 to 0.177 for one code per sentence (sum), 0.164 to 0.165 for three.

TF-IDF does better here, the reverse of the lookup benchmark. Its cosine score runs from 0 to 1 whatever the window's length, so a threshold of 0.3 drops weak matches; a BM25 score grows with the number of words in the window, so one threshold can't do the same job across short and long windows. TF-IDF is also about three times slower here (32 minutes against 12 when run side by side).

Even the better run finds about one gold code in four, and about one prediction in eight is right, so this is far from a coding tool. For both retrievers the best settings use the shortest windows in the grid (single sentences) and few codes each, which suggests the limit is search itself: phrases in a case report ("a positive right renal percussion") aren't written like code descriptions. The next step would be pulling out the condition phrases first (an NER model or an LLM) and searching those.

**What changed from the old evaluation:** `scripts/pipeline_v5.py` (February 2026, TF-IDF, April 2026 codes) reported a best macro F1 of 0.078, but its threshold sweep (0.03 to 0.08) sat below nearly every score and changed no result beyond the fourth decimal, it dropped all 3-character codes including billable ones such as I10, and it picked its best settings on the same dev notes it reported. The new command fixes all three and adds micro scores, so its figures aren't comparable with the old report.

### 6. Demo page

`demo/streamlit_app.py` is a small Streamlit 1.69.0 page for trying the search in a browser: type a phrase, pick how many results, and each result shows its code, what matched, its coding notes and the other codes in its category. It uses the same search as `icd10-search`, loaded once per server process, and opens with a notice that it is a demo, not medical coding advice, and that only a qualified coder should assign a code. In WSL, from the repository root:

```bash
uv sync --group demo
uv run --group demo streamlit run demo/streamlit_app.py
# then open http://localhost:8501 in a browser on Windows
```

Streamlit comes from the `demo` dependency group, so a plain `uv sync` doesn't install it. `.streamlit/config.toml` turns off Streamlit's usage statistics. `tests/test_demo.py` drives the page headless with Streamlit's `AppTest`.

## Running tests

```bash
uv run pytest
```

The test suite covers:

| File | What it tests |
|------|---------------|
| `tests/test_knowledge_base.py` | `KnowledgeBase` CSV load, `save()` / `load_from_parquet()` round-trip, entry integrity |
| `tests/test_retriever.py` | Both retrievers: ranking, edge cases, aliases, typos, with/without, save and load; `search_with_siblings()`; integration tests against `tests/data/test_v1.json` |
| `tests/test_index_defaults.py` | Index default codes: term keys, "see" references, partial codes, ambiguous and held-out terms, inclusion terms, the neoplasm and drug tables; rewording a query as the Index does; the default goes first in search |
| `tests/test_index_references.py` | Following "see" and "see also" references: word forms, "by site", traumatic fractures, loops; titles with text after a modifier |
| `tests/test_family_history.py` | Family-history queries, the "Conditions classifiable to" ranges, and searches with both retrievers |
| `tests/test_lay_terms.py` | Everyday word list: whole-word rewrites, longest match first, typo fix before rewrite, and the phrases that used to miss |
| `tests/test_demo.py` | The Streamlit demo page, headless: disclaimer, a search, the results slider, "no good match", no results |
| `tests/test_index_cache.py` | Saved index: built once, reused, rebuilt when the data or the index breaks |
| `tests/test_cli.py` | CLI output format, `--top-k` / `-k` flag, `--siblings` / `-s` flag, no-results message, "no good match" and `--closest` |
| `tests/test_note_eval.py` | Note-coding evaluation: CodiEsp gold loading, sentence windows, prediction limits, micro/macro and prefix scoring |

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
uv run ty check src/ scripts/ examples/ tests/ demo/
```

## Continuous integration

`.github/workflows/python-checks.yml` runs on every pull request and every push to `master`:

| Job | What it checks |
|-----|----------------|
| `code-health` | Health score of each changed Python file, before and after (warn mode: reports, never fails) |
| `ruff` | `ruff check` and `ruff format --check`, with the ruff version from `uv.lock` |
| `ty-pytest` | `ty check src/ scripts/ examples/ tests/ demo/` and `pytest`, after `uv sync --locked --all-groups` |
| `zizmor` | The workflows themselves: unpinned actions, risky triggers, broad token permissions |

Every action is pinned to a full commit SHA, the token is read-only, and no workflow uses `pull_request_target`.

## Project structure

```
data/
  raw/2027/
    codes.txt            # 74,880 billable codes as CDC publishes them
    tabular.xml          # Tabular list: chapters, sections, categories, notes
    index.xml            # Alphabetic Index (source of synonyms and benchmark terms)
    neoplasm.xml         # The Index's neoplasm table: codes by body site and behavior
    drugs.xml            # The Index's Table of Drugs and Chemicals: poisoning codes
  processed/2027/
    codes-enriched.parquet  # Joined output used by KnowledgeBase
    categories.csv, sections.csv, chapters.csv
    coding-notes.parquet       # Excludes, code first/also, use additional code, per code
    index-defaults.parquet     # The CDC Index's default code for each term's words
    index-words.parquet        # Words the Index points elsewhere, and other forms of its words
    seventh-characters.parquet # 7th-character meanings and where each list applies
    changes.md           # Codes added, deleted and revised since April 1, 2026
  test-datasets/
    codiesp/
      codiesp-gold.zip                    # CodiEsp CLEF eHealth 2020 (v4): notes and gold codes, unpacked on demand
    mdace/                                # MDACE code-evidence annotations (MIT), not used by the code yet
benchmarks/
  lookup/
    lay-phrases.jsonl          # Hand-written everyday phrases and their codes
    index-terms-heldout.jsonl  # Alphabetic Index terms kept out of any synonym index
results/
  note_eval_<timestamp>.md               # Note-coding evaluation reports
  pipeline_v5_<timestamp>.md             # Reports from the old note evaluation (Feb 2026)
  lookup_benchmark_<timestamp>.md        # Lookup benchmark reports
demo/
  streamlit_app.py       # Streamlit demo page (uv run --group demo streamlit run demo/streamlit_app.py)
examples/
  tfidf-demo/            # Step-by-step TF-IDF exploration scripts
scripts/
  check_wheel.py         # CI: checks the built wheel holds the package and nothing else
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
    lay_terms.py         # Everyday words and abbreviations rewritten before search ("COPD")
    guidance.py          # Coding notes and 7th-character meaning for a code (`icd10-search -g`)
    benchmark.py         # `icd10-benchmark`: hit@1, hit@5 and MRR for phrase to code
    note_eval.py         # `icd10-note-eval`: code whole CodiEsp notes, tune on train, score on dev
tests/
  test_cli.py            # CLI output format, flags, no-results behaviour
  test_knowledge_base.py # KnowledgeBase unit + round-trip tests
  test_note_eval.py      # Note-coding evaluation tests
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
    release/             # Tiny codes.txt and tabular, index, neoplasm and drug XML fixtures
```

## License

The code in this repository is released under the [MIT License](LICENSE). The ICD-10-CM files in `data/raw/` are public US government data from CDC/NCHS. The CodiEsp corpus in `data/test-datasets/codiesp/` keeps its own CC BY 4.0 license, and the MDACE annotations in `data/test-datasets/mdace/` their own MIT license.
