"""The installed package exposes the icd10-search command and its modules."""

from importlib.metadata import entry_points

import icd10_codes.cli


def test_icd10_search_entry_point_targets_package_cli() -> None:
    (ep,) = entry_points(group="console_scripts", name="icd10-search")
    assert ep.value == "icd10_codes.cli:app"
    assert ep.load() is icd10_codes.cli.app
