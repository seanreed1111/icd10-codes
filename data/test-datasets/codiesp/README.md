# CodiEsp — ICD-10 Benchmark Dataset

**Source:** CLEF eHealth 2020 Shared Task
**License:** CC BY 4.0
**Zenodo corpus:** https://zenodo.org/records/3693570
**Zenodo gold standard:** https://zenodo.org/records/3837305
**Project page:** https://temu.bsc.es/codiesp/

---

## Overview

1,000 Spanish clinical case documents manually coded by professional coders using CIE-10
(the Spanish adaptation of ICD-10-CM/PCS). Machine-translated English versions of each
document are included in `text_files_en/`.

| Split | Documents |
|-------|-----------|
| train | 500 |
| dev | 250 |
| test | 250 |
| background (gold only) | 2,751 unannotated |

---

## Directory Structure

Only the gold standard's zip is kept in git. `uv run icd10-note-eval unpack` (or the first
`icd10-note-eval run`) unpacks it into `gold/`, which git ignores.

```
codiesp/
├── codiesp-gold.zip                   # Zenodo 3837305 (v4), tracked in git
└── gold/                              # Unpacked from the zip, git-ignored
    └── final_dataset_v4_to_publish/
        ├── train/
        │   ├── trainD.tsv             # Diagnosis code annotations
        │   ├── trainP.tsv             # Procedure code annotations
        │   ├── trainX.tsv             # Explainability annotations (evidence spans)
        │   ├── text_files/            # Spanish clinical case text (.txt)
        │   └── text_files_en/         # English machine-translated text (.txt)
        ├── dev/     (same structure)
        ├── test/    (same structure; icd10-note-eval never reads it)
        └── background/
            ├── text_files/            # 2,751 unannotated background docs
            └── text_files_en/
```

The earlier v2 corpus release (Zenodo 3693570, `codiesp-corpus.zip`) is no longer kept: v4
has the same notes with revised annotations, plus the test labels.

---

## Annotation Format

The `.tsv` files are tab-separated with no header: `doc_id <TAB> icd10_code`

```
S0004-06142005000700014-1    n44.8
S0004-06142005000700014-1    z20.818
S0004-06142005000700014-1    r60.9
```

- `doc_id` matches the filename stem in `text_files/` (e.g., `S0004-06142005000700014-1.txt`)
- ICD-10 codes are lowercase (normalize to uppercase to match ICD-10-CM standard)
- One row per code; a document can have multiple codes

Sub-tasks:
- **D** (Diagnosis) — ICD-10-CM codes
- **P** (Procedure) — ICD-10-PCS codes
- **X** (Explainability) — evidence text spans that justify each code assignment

---

## Usage Example

```python
from icd10_codes.note_eval import load_split, read_note
from icd10_codes.settings import Settings

codiesp = Settings().codiesp_dir  # run `uv run icd10-note-eval unpack` first
note_ids, gold = load_split(codiesp, "train")  # codes upper case, no dots
print(note_ids[0], sorted(gold[note_ids[0]]))
print(read_note(codiesp, "train", note_ids[0])[:200])
```

---

## Notes

- Documents are formal clinical case reports — more structured than nursing notes or ED summaries.
- Multi-label: each document has between 1 and ~20 ICD-10 codes.
- `uv run icd10-note-eval run` uses it to measure note coding: tune on train, score on dev.
