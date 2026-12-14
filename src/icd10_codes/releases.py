"""ICD-10-CM code-set releases this tool knows how to download and build.

Each release is one CDC/NCHS publication of the code set. CMS hosts the same files as zips;
the URLs below are the ones listed on https://www.cms.gov/medicare/coding-billing/icd-10-codes.
Add a new entry each October (and each April when CDC posts a mid-year update).
"""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Release:
    """One ICD-10-CM release and where to get its files."""

    name: str
    """Short id used in settings and folder names, such as "2027"."""
    label: str
    """Human-readable name, such as "FY2027 (October 1, 2026)"."""
    effective_from: date
    effective_to: date
    descriptions_zip_url: str
    """Zip with the code descriptions in tabular order (holds the codes .txt file)."""
    tables_zip_url: str
    """Zip with the tabular list and alphabetic index as XML."""

    def is_effective_on(self, day: date) -> bool:
        return self.effective_from <= day <= self.effective_to


RELEASES: dict[str, Release] = {
    "2027": Release(
        name="2027",
        label="FY2027 (October 1, 2026)",
        effective_from=date(2026, 10, 1),
        effective_to=date(2027, 9, 30),
        descriptions_zip_url="https://www.cms.gov/files/zip/2027-code-descriptions-tabular-order.zip",
        tables_zip_url="https://www.cms.gov/files/zip/2027-code-tables-tabular-index.zip",
    ),
}

DEFAULT_RELEASE = "2027"
