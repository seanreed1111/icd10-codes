from pathlib import Path

import polars as pl

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
OUTPUT = PROCESSED / "icd10cm-codes-enriched-April-1-2026.csv"


def main() -> None:
    codes = pl.read_csv(RAW / "icd10cm-codes-April-1-2026.csv")
    categories = pl.read_csv(RAW / "icd10cm-categories-April-1-2026.csv")

    # Rename to avoid collision with codes 'description'
    categories = categories.rename(
        {
            "ICD10-CM-CODE": "category_code",
            "description": "category_description",
        }
    )

    # Derive join key from first 3 chars of full code, then reorder columns
    enriched = (
        codes.with_columns(
            pl.col("ICD10-CM-CODE").str.slice(0, 3).alias("category_code")
        )
        .join(categories, on="category_code", how="left")
        .select(
            "ICD10-CM-CODE",
            "description",
            "category_code",
            "category_description",
            "section",
            "chapter",
        )
    )

    PROCESSED.mkdir(parents=True, exist_ok=True)
    enriched.write_csv(OUTPUT)
    print(f"Wrote {enriched.height:,} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
