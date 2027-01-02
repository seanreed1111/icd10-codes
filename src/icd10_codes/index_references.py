"""Follow the Alphabetic Index's "see" references to the code they end at.

The Index points from everyday words to the place that holds the code, in its own
shorthand: "Attack, heart" says "see Infarct, myocardium", and the term that has the code
is titled "Infarct, infarction" > "myocardium, myocardial". IndexReferences walks the
Index's term tree level by level, so a reference finds its term when each part matches:

- the title itself, or its first part ("Fracture, femur" finds "femur, femoral");
- another form of the same word in the title ("myocardium" in "myocardial, myocardium");
- with nothing left over, apart from "by site" and similar endings, which tell a coder to
  pick a subterm: "see Ulcer, pressure, by site" ends at "Ulcer, pressure", the code for an
  unspecified site;
- the title plus "NEC" ("see Displacement, intervertebral disc" finds "intervertebral disc
  NEC"), when nothing matches without it;
- "Fracture" alone means the main term "Fracture, traumatic", not "Fracture,
  pathological" (cdc_files.USUAL_MAIN_TERMS).
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

import polars as pl

from icd10_codes.cdc_files import CODE_COLUMN, NEOPLASM_BEHAVIORS, main_term_name

# A reference can lead to another one: "Fracture, hip" > "Fracture, femur, neck" >
# "Fracture, femur, upper end, neck". The limit only stops a loop.
MAX_SEE_STEPS = 5
_BY_SITE = re.compile(r",? by (?:site|type)\b[^,]*(?=,|$)")
_WORD_FORM_PREFIX = 3
# Titles whose two words are forms of one another without sharing their first letters.
_IRREGULAR_FORMS = (
    {"ani", "anus"},
    {"tear", "torn"},
    {"tooth", "teeth"},
)


def word_forms(title: str) -> list[str]:
    """The forms of one word in a title such as "myocardium, myocardial".

    Only titles made of single words that start with the same three letters count: in
    "Ulcer, ulcerated" each word can stand for the title, but in "back, lower" they can't.
    ("Tear, torn" and "tooth, teeth" count too.)
    Any other title is returned whole.
    """
    parts = [p.strip() for p in title.split(",") if p.strip()]
    lowered = {p.lower() for p in parts}
    same_word = len({p[:_WORD_FORM_PREFIX] for p in lowered}) == 1
    if lowered in _IRREGULAR_FORMS or (
        len(parts) > 1 and same_word and all(" " not in p for p in parts)
    ):
        return parts
    return [title]


def _normal(text: str) -> str:
    return " ".join(text.lower().split())


def reference_parts(reference: str) -> list[str]:
    """A reference's parts, lower case, without "by site" and its like.

    References name a neoplasm's behavior before or after its site ("Neoplasm, bone,
    malignant"); it goes second here, as in read_neoplasm_entries.
    """
    parts = [p for p in _BY_SITE.sub("", _normal(reference)).split(", ") if p]
    if parts[:1] == ["neoplasm"]:
        behaviors = set(NEOPLASM_BEHAVIORS.values())
        parts.sort(key=lambda p: (p != "neoplasm", p not in behaviors))
    return parts


@dataclass
class _Node:
    code: str | None = None
    see: str | None = None
    children: dict[str, list["_Node"]] = field(default_factory=dict)


class IndexReferences:
    """The Index as a tree, built from read_index_entries, to look references up in."""

    def __init__(self, entries: pl.DataFrame) -> None:
        self._root = _Node()
        by_path: dict[tuple[str, ...], _Node] = {(): self._root}
        for titles, code, see in entries.select(
            "titles", CODE_COLUMN, pl.coalesce("see", "see_also")
        ).iter_rows():
            path: tuple[str, ...] = ()
            node = self._root
            for title in titles:
                path = (*path, title)
                child = by_path.get(path)
                if child is None:
                    child = by_path[path] = _Node()
                    first = (
                        main_term_name(title)
                        if node is self._root
                        else title.split(",")[0]
                    )
                    names = {title, first, *word_forms(title)}
                    for name in {_normal(n) for n in names}:
                        node.children.setdefault(name, []).append(child)
                node = child
            node.code = node.code or code
            node.see = node.see or see

    def _walk(self, node: _Node, parts: list[str]) -> Iterator[_Node]:
        if not parts:
            yield node
            return
        # A title can hold commas itself, so try the longest run of parts first.
        for size in range(len(parts), 0, -1):
            name = ", ".join(parts[:size])
            children = node.children.get(name) or node.children.get(f"{name} nec", [])
            for child in children:
                yield from self._walk(child, parts[size:])

    def code_for(self, reference: str, subterm: str = "") -> str | None:
        """The code a reference ends at, billable or not; None when it leads nowhere.

        subterm is what the referring term was about. When the target lists it too, that
        is where a coder would go on to: "Pain, foot" says "see Pain, limb, lower", which
        has a subterm "foot".
        """
        if subterm:
            exact = self.code_for(f"{reference}, {subterm}")
            if exact is not None:
                return exact
        for _ in range(MAX_SEE_STEPS):
            parts = reference_parts(reference)
            if not parts:
                return None
            found = list(self._walk(self._root, parts))
            code = next((n.code for n in found if n.code), None)
            if code is not None:
                return code
            see = next((n.see for n in found if n.see), None)
            if see is None:
                return None
            reference = see
        return None

    def leads_somewhere(self, reference: str) -> bool:
        """Whether the Index has the term a reference names, with or without a code."""
        parts = reference_parts(reference)
        return bool(parts) and next(self._walk(self._root, parts), None) is not None
