"""Check that a built wheel ships only the icd10_codes package (no data, tests or scripts).

Usage: python scripts/check_wheel.py dist/icd10_codes-*.whl
"""

import sys
import zipfile
from pathlib import Path


def top_level_names(wheel: Path) -> set[str]:
    with zipfile.ZipFile(wheel) as zf:
        return {name.split("/")[0] for name in zf.namelist()}


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    names = top_level_names(Path(argv[0]))
    unexpected = {
        n for n in names if n != "icd10_codes" and not n.endswith(".dist-info")
    }
    print(f"wheel top-level entries: {sorted(names)}")
    if unexpected:
        print(f"unexpected entries: {sorted(unexpected)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
