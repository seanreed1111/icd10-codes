# Changelog

## [Unreleased]

### Added

- "No good match": when only a stray word of the phrase fits, `icd10-search` and the demo page say so instead of showing an unrelated code. `icd10-search --closest` (`-c`) and a switch on the demo page show the closest codes anyway. `Retriever.is_good_match` is the check, and the benchmark report counts what it hides. On 200 new phrases it hides 56 of 87 wrong first answers and 14 of 105 right ones
- Animal bites and stings come from the drug table ("spider bite" T63.391A, "wasp sting" T63.461A); Index terms that give only a subcategory have a default ("earache" H92.09); a syndrome or a disease named after someone is found without that word ("dry eyes" H04.129)
- Queries are also reworded with a main term's "-ed" form ("sprained wrist" S63.509A) and with a word split or two joined ("broken collarbone" S42.009A, "hammertoe" M20.40)
- Everyday word list: 149 entries and nine that count only as the whole query ("cold sore", "ringing in ears", "blood clot in leg", "cavity"). Typo correction leaves listed words alone. "Recurrent" codes need a word that says so
- Lookup benchmark: everyday phrases 0.903 to 0.947 hit@1, held-out Index terms 0.520 to 0.530; 200 new, harder phrases not in the repo 0.475 to 0.525
- Note-coding evaluation with the new search: micro F1 0.132 with BM25, unchanged, and 0.165 to 0.180 with TF-IDF (0.177 to 0.180 with the settings held fixed)

- The CDC Index's neoplasm table and Table of Drugs and Chemicals (`neoplasm.xml`, `drugs.xml`): "throat cancer" finds C14.0 instead of C05.2, "brain tumor" D49.6 instead of A52.17, "opioid overdose" T40.2X1A instead of Y63.2. Tabular inclusion terms give default codes too ("snapping knee" M23.8X9). `index-defaults.parquet` grows from 340,154 to 408,749 keys (4.9 to 6.0 MB)
- A query no Index term matches is reworded as the Index does (new `index-words.parquet`): "stomach ache" as "stomach pain" (R10.9), "cut finger" as "laceration finger" (S61.219A), "testicular cancer" as cancer of the testis (C62.90)
- A reference goes on to the target's subterm for the same thing ("foot pain" finds M79.673), and never takes a query that is a code's exact description ("hypertensive urgency" finds I16.0)
- Assault, self-harm, undetermined-intent, remission and relapse codes need a word that says so: "bee sting" finds T63.441A and "leukemia" C95.90
- Everyday word list: 99 entries ("lower back pain", "ingrown", "mouth ulcer", "acl", "dog bite", "overdose") and two that count only as the whole query ("smoking", "overdose")
- Lookup benchmark: everyday phrases 0.866 to 0.903 hit@1, held-out Index terms 0.500 to 0.520; 240 new phrases not in the repo 0.629 to 0.762
- Note-coding evaluation with the new search: micro F1 0.131 to 0.132 with BM25, and 0.176 to 0.165 with TF-IDF, whose tuning picked another setting of two that nearly tie (with the settings held fixed it is 0.176 to 0.177)

- Index references are followed to their code whatever form of a word they use (`index_references.py`): "heart attack" finds I21.9, "broken hip" S72.009A, "flat feet" M21.40 and "bedsore" L89.90. A partial code now becomes the billable code under it that adds no detail, with the initial encounter and a closed fracture as the default. `index-defaults.parquet` grows from 204,614 to 340,154 keys (3.3 to 4.9 MB)
- "Family history of X" looks up X and gives the family-history code whose "Conditions classifiable to ..." range in the tabular list holds it (`family_history.py`, new `family-history.parquet`): "family history of hypertension" finds Z82.49 instead of Z80.6, leukemia
- A word the code set hyphenates is found without its hyphen: "preeclampsia" finds O14.90 instead of nothing
- "cancer", "skin cancer", "metastatic cancer" and "morning sickness" in the everyday word list (87 entries); secondary-cancer and history codes need a word that says so. Aliases that hold a listed word are also indexed rewritten
- Lookup benchmark: everyday phrases 0.802 to 0.866 hit@1, held-out Index terms 0.500 unchanged. Five of the fixed phrases are benchmark phrases; the README lists fairer checks
- Note-coding evaluation with the new search: micro F1 0.127 to 0.131 with BM25 and 0.167 to 0.176 with TF-IDF

- A Streamlit 1.69.0 demo page, `demo/streamlit_app.py` (`uv run --group demo streamlit run demo/streamlit_app.py`): search a phrase, see each code with what matched, its coding notes and its category's other codes, under a notice that it is a demo and not medical coding advice. Streamlit is in a new `demo` dependency group; CI type-checks `demo/` and `tests/test_demo.py` drives the page headless

- Everyday words and abbreviations: 84 entries in `lay_terms.py` ("COPD", "gallstones", "strep throat", "sore throat", "heart attack") are rewritten into the code set's words before search, after typo fixes. "COPD" now finds J44.9 and "gallstones" K80.20. The everyday score rises from 0.696 to 0.802, but the list's author had seen those phrases, so that rise is not a fair measure
- Codes that need a word that says so: pregnancy (O) and newborn (P) codes, later-encounter codes ("subsequent encounter", "sequela") and open-fracture codes score 0.8 of their match unless the query has a word for that ("pregnancy", "sequela", "open"), and so does a code whose description says "without" a word the query asks for. "UTI" and "DVT" now find N39.0 and I82.409 instead of neonatal and postpartum codes. Held-out Index terms 0.493 to 0.500 hit@1; everyday phrases without a listed word 0.762 to 0.801
- Index defaults also key each term with its optional words (the Index's parenthesized nonessential modifiers): "urinary tract infection" matches "Infection, urinary (tract)". 204,614 keys, up from 72,089; `read_index_entries` has a `modifiers` column

- `icd10-note-eval unpack` unpacks `codiesp-gold.zip` into the git-ignored `data/test-datasets/codiesp/gold/`; `icd10-note-eval run` does it itself when the folder is missing. New `ICD10_CODIESP_ZIP` setting

- `icd10-note-eval` (`note_eval.py`): the note-coding evaluation on CodiEsp, rewritten. It tunes window size, results per window, score threshold, votes and max/sum on the train split (500 notes) and scores the best once on dev (250 notes), with micro and macro precision, recall and F1. Billable 3-character gold codes such as I10 now count, and gold codes not billable in the release are scored in a second, prefix-match view. On dev: micro F1 0.127 with BM25 and 0.167 with TF-IDF (macro 0.124 and 0.157)
- `ICD10_CODIESP_DIR` setting for the CodiEsp folder

- CDC Index default first: when a query's words match an Alphabetic Index term, the code the Index gives for it goes first ("asthma" J45.909, "appendicitis" K37, "cholelithiasis" K80.20). `icd10-refresh-data` writes `index-defaults.parquet` (`index_defaults.py`), leaving out the held-out benchmark terms. Lay phrases' hit@1 goes from 0.575 to 0.656 against the old answers (0.573 to 0.653 on the held-out half); Index terms unchanged
- Ten lay benchmark answers now match the Alphabetic Index's default for the phrase's exact words (appendicitis K37, pink eye H10.029, depression F32.A and seven more, listed in the README); "anorexia" and "bedwetting" keep their answers. Against the corrected answers, lay hit@1 is 0.607 before the Index default and 0.696 after
- `cdc_files.read_index_entries` has a `lookup` column: the term with its main term cut to the first part, the form "see" references use

- General code first: among codes scoring within 5% of the best, the one whose description adds the fewest details the query didn't ask for goes first, then an "unspecified" code that holds every query word. Lay phrases' hit@1 goes from 0.482 to 0.575 (0.508 to 0.573 on the half not used to choose the rule); Index terms from 0.477 to 0.493
- `icd10-search` says when it corrected a typo ("Searched for ... (corrected from ...)"), and `Retriever.correct_query` returns the corrected query
- Typo fixes prefer the plural or singular form, then a word with the same letters, then the more common word, so "strep thorat" becomes "strep throat" rather than "strep thorax"

- `Bm25Retriever` (bm25s 0.3.18), now the default search: hit@1 0.383 to 0.497 and hit@5 0.677 to 0.751 on the lookup benchmark (typo cases aside), 3 ms per query instead of about 40 ms. `ICD10_SEARCH_USES_TFIDF=true` switches back to TF-IDF
- A `Retriever` Protocol that both retrievers implement, and `index_cache.load_retriever`, which saves the fitted index (no pickle) and reloads it until `codes-enriched.parquet` changes. `icd10-search` takes about 1.6 s instead of 4.4 s
- Typo correction with rapidfuzz 4.0.1: a query word one edit from an index word is corrected. A new `typo` benchmark source (lay phrases with two letters swapped) goes from hit@1 0.087 to 0.482
- The benchmark report records the index load time and search time per query

- `icd10-search --guidance` (`-g`) shows each result's Excludes1 and Excludes2 notes, code first, code also and use additional code notes, and the meaning of its 7th character, gathered from its category and subcategories (`guidance.py`). `icd10-refresh-data` writes them to `coding-notes.parquet` and `seventh-characters.parquet`

- Search covers the CDC synonyms: `icd10-refresh-data` fills `description_aliases` from tabular inclusion terms, Alphabetic Index terms and "see" references (`synonyms.py`), leaving out the benchmark's held-out Index terms. Lay phrases now find their code first 47% of the time (was 25%), and in the top 5 72% (was 46%)
- `SearchResult.matched_text` and a `matched:` line in `icd10-search` output show which alias matched
- `cdc_files.read_index_entries` and `cdc_files.read_tabular_inclusion_terms`

- `icd10-benchmark`: a lookup benchmark reporting hit@1, hit@5 and MRR on 20 `test_v1` cases, 247 hand-written lay phrases and 300 held-out Alphabetic Index terms, with a markdown report in `results/`. Baseline for TF-IDF on FY2027: hit@1 0.307, hit@5 0.503, MRR 0.391
- `cdc_files.read_index_terms` reads the Alphabetic Index XML
- `ICD10_BENCHMARK_DIR` and `ICD10_RESULTS_DIR` settings

- The code set is the ICD-10-CM FY2027 release (effective October 1, 2026 through September 30, 2027), replacing the April 1, 2026 update. `data/processed/2027/changes.md` lists the codes added, deleted and revised
- `ICD10_RELEASE` (default `2027`) and `ICD10_DATA_DIR` settings, read with pydantic-settings from the environment or `.env`
- `icd10-refresh-data` command: downloads the two CMS zips with httpx2 (or takes local copies), rebuilds `data/raw/<release>/` and `data/processed/<release>/`, and with `--compare-to` writes the code changes
- `icd10-search` warns on stderr when the release in use is past its effective dates
- Tests that every expected code in `tests/data/test_v1.json` exists in the committed release

### Changed

- **Breaking:** `icd10-search` prints "No good match" instead of codes for phrases that fit no code well; add `--closest` for the old output. The `Retriever` and benchmark `Searcher` Protocols gain `is_good_match`. First results change again for many everyday queries, and `index-defaults.parquet` and `index-words.parquet` have to be rebuilt with `icd10-refresh-data` for any release built earlier

- **Breaking:** the first result changes again for many everyday queries, mostly cancers, tumors, poisonings and injuries. Search uses a new `index-words.parquet`, and `icd10-refresh-data` needs the neoplasm and drug XML files in the CMS tables zip: run it for any release built earlier. `build_index_defaults` takes the parsed Index entries (from `read_index_entries` and `read_neoplasm_entries`) instead of a path. `retriever.DESCRIPTION_START_WORDS` is replaced by `NEEDS_A_WORD`

- **Breaking:** the first result changes for many everyday queries. `index_cache.load_retriever` returns a `FamilyHistoryRetriever` around a `DefaultFirstRetriever` around a `LayTermRetriever` (the last two swapped places), and needs a `family-history.parquet` for family-history queries: run `icd10-refresh-data` for any release built earlier. `read_index_entries` has new `see_also` and `titles` columns and returns terms that have only a "see also". The list entry "family history of heart attack" is gone, since the new rule covers it

- **Breaking:** result order changes for queries without a pregnancy, newborn, later-encounter or open-fracture word, and where a code contradicts the query's with/without. `index_cache.load_retriever` always returns a `LayTermRetriever` (wrapping `DefaultFirstRetriever` when the release has Index defaults), so `isinstance(load_retriever(), Bm25Retriever)` is false; use `.name`. `correct_query` now returns the rewritten query ("COPD" gives "chronic obstructive pulmonary disease")

- **Breaking:** the repository keeps only `codiesp-gold.zip` for CodiEsp. The unpacked `corpus/` and `gold/` folders and the older v2 `codiesp-corpus.zip` (15,022 files, 49 MB) are no longer tracked; a fresh clone runs `uv run icd10-note-eval unpack` (or just `run`). The COT-SYMP-ICD10-2024 copy (no license stated), `scripts/convert_cot_symp_to_json.py` and the `scripts` dependency group with pyarrow are removed. Git history is unchanged, so older commits still have the files

- **Breaking:** `scripts/pipeline_v5.py`, `icd10_codes.codiesp` and the gold Parquet under `data/test-datasets/codiesp/data-pipeline/` are removed; `icd10-note-eval run` replaces them and reads `trainD.tsv` and `devD.tsv` directly. The old `IGNORE_THREE_CHARACTER_CODE` parameters go with them, with no setting in their place: the report shows both gold views instead. Its figures aren't comparable with the old `pipeline_v5_*.md` reports

- **Breaking:** `index_cache.load_retriever` returns a `DefaultFirstRetriever` wrapping BM25 or TF-IDF whenever the release has `index-defaults.parquet`, so the first result changes for queries that match an Index term ("asthma" gave J45.998, now J45.909). `Retriever.name` is now a read-only property in the Protocol; classes with a `name` class variable still satisfy it

- **Breaking:** the `Retriever` Protocol gains `correct_query`; result order changes for phrases whose top codes nearly tie

- **Breaking:** `icd10-search` and `icd10-benchmark` use BM25 by default, so scores are BM25 scores (no upper bound) instead of cosine similarity (0 to 1), and result order changes. BM25 keeps "with", "without", "not", "no" and "nor" as words
- **Breaking:** the benchmark's "All" row now includes the 195 `typo` cases, so it isn't comparable with earlier reports

- Remove the unused `deepeval` dev dependency (44 packages leave the lock file). Its pytest plugin tried to send usage data to an outside service on every test run

- **Breaking:** `description_aliases` holds only other names and never repeats the description; a table without the column gives empty lists. Parquet files whose aliases column is a plain string no longer load
- **Breaking:** `SearchResult` and `SearchResultWithSiblings` take a required `matched_text` field

- **Breaking:** data files moved to `data/raw/<release>/{codes.txt,tabular.xml,index.xml}` and `data/processed/<release>/`; the enriched table is `codes-enriched.parquet` instead of `icd10cm-codes-enriched-April-1-2026.csv`
- **Breaking:** the April 1, 2026 files are removed, with the unused drug, neoplasm and external-cause index XML
- **Breaking:** `icd10_codes.enrich_codes` is removed; use `icd10-refresh-data`. `knowledge_base.PROJECT_ROOT`, `PROCESSED`, `CODES_FILE_NAME` and `CODES_FILE_PATH` are removed; `KnowledgeBase()` loads the path `Settings` picks

- **Breaking:** the code is now an installable package, `icd10_codes`, built with hatchling. Import `icd10_codes.knowledge_base`, `icd10_codes.retriever` and `icd10_codes.cli` instead of the bare module names, and run the CLI as `uv run icd10-search` instead of `python src/cli.py`
- Move `src/scripts/enrich_codes.py` to `icd10_codes.enrich_codes` and `src/scripts/parse_codiesp.py` to `icd10_codes.codiesp` (run with `python -m`); move `src/pipeline_v5.py` and `convert_cot_symp_to_json.py` to `scripts/`, and the TF-IDF teaching scripts to `examples/tfidf-demo/`
- `ICD10Code.category` is typed as the 3-character category code (`str`), `chapter` as the chapter number (`int`), and `description_aliases` is a `list[str]`; Parquet files written with string aliases still load
- Remove the unused `Category` and `Chapter` dataclasses
- CI builds the wheel and checks that it ships only the `icd10_codes` package; `ty` also checks `scripts/` and `examples/`

## [Unreleased] - 2026-02-27

### Added

- Add multi-label ICD-10 retrieval pipeline (`src/pipeline_v5.py`) — evaluates the system's ability to predict sets of diagnosis codes for full clinical notes using a sliding-window chunking approach over the 250-document CodiEsp dev split ([`95ec8e6`](https://github.com/seanreed1111/icd10-codes/commit/95ec8e6))
- Add timestamped markdown evaluation reports saved to `results/` after each pipeline run — includes baseline table, parameter sweep sorted by F1 descending, and best configuration highlighted
- Add parameter sweep across 27 configurations (`window`, `top_k`, `threshold`) reusing a single shared TF-IDF index for performance

### Changed

- Update README with pipeline documentation, parameters table, example console output, and updated project structure

---

## [0.1.0](https://github.com/seanreed1111/icd10-codes/releases/tag/0.1.0) - 2026-02-26

### Added

- Add CodiEsp diagnosis parser with code normalization — uppercases all letters and strips punctuation before aggregating codes per clinical text file ([`9e0781e`](https://github.com/seanreed1111/icd10-codes/commit/9e0781eebb25678f449e7fcab6037c4636c64d91), [#1](https://github.com/seanreed1111/icd10-codes/pull/1))
- Add CLI for ICD-10 code lookup by natural-language condition description ([`7eccfd4`](https://github.com/seanreed1111/icd10-codes/commit/7eccfd45fd158bb5ce64d7015b8ec0de7ec4495f))
- Add natural-language search functions to KnowledgeBase ([`a4afeb4`](https://github.com/seanreed1111/icd10-codes/commit/a4afeb473b303a085e734ddeceb822c03656a8a1))
- Add load/save methods to KnowledgeBase for Parquet persistence ([`3debd23`](https://github.com/seanreed1111/icd10-codes/commit/3debd23e2b711e280315f72de8e63c61ef08f2b4))
- Add TF-IDF search examples ([`0e7da8a`](https://github.com/seanreed1111/icd10-codes/commit/0e7da8aaa6512a98a1a7a6244dcaba6a5a6e7e68))
- Add CodiEsp test datasets ([`a8f7b88`](https://github.com/seanreed1111/icd10-codes/commit/a8f7b88e82b538a3df625eb4559ffd112108b576))
- Add pre-commit hooks with ruff linting and formatting ([`152bcf7`](https://github.com/seanreed1111/icd10-codes/commit/152bcf756c49e295b56656344596d31df746fbf2))
- Add initial ICD-10 codes CSV ([`c4cad6b`](https://github.com/seanreed1111/icd10-codes/commit/c4cad6be9e23491651d4c64e9f5b14dfaae225cd))

### Changed

- Restructure project directories ([`92e90e2`](https://github.com/seanreed1111/icd10-codes/commit/92e90e2e45719fabbfccbec55e8e465b0bd65968))
- Renormalize code data ([`afcffcd`](https://github.com/seanreed1111/icd10-codes/commit/afcffcd96224a12b429916e8f0da7f4a34ee9931))

### Fixed

- Fix tests to use `load_from_parquet` after persistence refactor ([`74168ae`](https://github.com/seanreed1111/icd10-codes/commit/74168aecda8f680caf4a1e4434aa5f758043dd60))
