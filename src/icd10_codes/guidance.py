"""Coding guidance for a code: what not to code with it, what to add, and its 7th character.

The tabular list puts instructions on categories and subcategories, and they apply to
every code beneath. For a billable code such as S72009A, the guidance gathers the notes
on S72, S720, S7200 and S72009 (and the code itself):

- Excludes1: conditions never coded together with this one;
- Excludes2: conditions that are not part of this one but may be coded alongside;
- Code first, Code also, Use additional code: codes to add, and in what order;
- the meaning of its 7th character, from the nearest 7th-character list above it.

Chapter and section notes are not included.
"""

from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from icd10_codes.cdc_files import CODE_COLUMN

KIND_LABELS = {
    "excludes1": "Excludes1",
    "excludes2": "Excludes2",
    "codeFirst": "Code first",
    "codeAlso": "Code also",
    "useAdditionalCode": "Use additional code",
}


@dataclass(frozen=True)
class GuidanceNote:
    kind: str  # one of KIND_LABELS' keys
    source: str  # the code the note sits on, with its dot (S72, S72.0)
    note: str

    @property
    def label(self) -> str:
        return KIND_LABELS[self.kind]


@dataclass(frozen=True)
class SeventhCharacter:
    character: str
    meaning: str
    source: str  # where the 7th-character list is defined, with its dot


@dataclass(frozen=True)
class CodingGuidance:
    code: str
    notes: list[GuidanceNote] = field(default_factory=list)
    seventh_character: SeventhCharacter | None = None


def with_dot(code: str) -> str:
    """S72009A -> S72.009A; a 3-character category stays as it is."""
    return code if len(code) <= 3 else f"{code[:3]}.{code[3:]}"


class GuidanceIndex:
    """Look up coding guidance from the notes and 7th-character tables."""

    def __init__(self, notes: pl.DataFrame, seventh_characters: pl.DataFrame) -> None:
        self._notes: dict[str, list[tuple[str, str]]] = {}
        for code, kind, note in notes.select(CODE_COLUMN, "kind", "note").iter_rows():
            self._notes.setdefault(code, []).append((kind, note))
        self._sevenths: dict[str, dict[str, str]] = {}
        for code, char, meaning in seventh_characters.select(
            CODE_COLUMN, "character", "meaning"
        ).iter_rows():
            self._sevenths.setdefault(code, {})[char] = meaning

    @classmethod
    def from_files(
        cls, notes_path: Path, seventh_characters_path: Path
    ) -> "GuidanceIndex":
        return cls(
            pl.read_parquet(notes_path), pl.read_parquet(seventh_characters_path)
        )

    def for_code(self, code: str) -> CodingGuidance:
        prefixes = [code[:n] for n in range(3, len(code) + 1)]
        notes = [
            GuidanceNote(kind=kind, source=with_dot(prefix), note=note)
            for kind in KIND_LABELS
            for prefix in prefixes
            for note_kind, note in self._notes.get(prefix, [])
            if note_kind == kind
        ]
        seventh = None
        if len(code) == 7:
            for prefix in reversed(prefixes[:-1]):
                meanings = self._sevenths.get(prefix)
                if meanings is not None:
                    meaning = meanings.get(code[6])
                    if meaning is not None:
                        seventh = SeventhCharacter(code[6], meaning, with_dot(prefix))
                    break
        return CodingGuidance(code=code, notes=notes, seventh_character=seventh)
