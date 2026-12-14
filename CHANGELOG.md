# Changelog

## [Unreleased]

### Changed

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
