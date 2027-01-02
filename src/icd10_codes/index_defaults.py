"""The CDC Alphabetic Index's own default code for a term, put first in search results.

Coders look a term up in the Index and take the code it gives: "Asthma, asthmatic" gives
J45.909, "Appendicitis" gives K37, and "Cholelithiasis" says "see Calculus, gallbladder",
which gives K80.20. This module turns those entries into a map from a term's words to its
one default code, and DefaultFirstRetriever puts that code first when a query's words
match a term exactly.

How a term becomes a key:

- its text, and its lookup form (the main term cut to its first part, so "Asthma,
  asthmatic" also gives "Asthma"), are reduced to lower-case content words, with a
  plural "s" dropped ("gallstones" and "gallstone" match);
- "see" references, and a "see also" when a term has nothing else, are followed to their
  code (index_references.py);
- a code that isn't billable is replaced by the one billable code under it that adds no
  detail (H10.02- becomes H10.029, S72.00- becomes S72.009A); when there is no such code,
  the term is skipped;
- each form of a title's words gives a key of its own, so "myocardial infarction" matches
  "Infarct, infarction, myocardium, myocardial";
- a key that leads to more than one code is ambiguous and dropped, and so is one that
  a reference takes to another code than the one with that exact description;
- a term's nonessential modifiers (the parenthesized words the Index marks as optional)
  give extra keys, so "urinary tract infection" matches "Infection, urinary (tract)".
  Those keys only fill gaps and never override a key made from a term's own words.

Index terms held out for the lookup benchmark are left out, along with any key that
equals a held-out term's key, so they can't leak into the ranking.
"""

import bisect
import itertools
import math
import re
from collections import defaultdict
from collections.abc import Iterator
from enum import IntEnum
from pathlib import Path

import polars as pl

from icd10_codes.cdc_files import CODE_COLUMN, main_term_name
from icd10_codes.index_references import (
    IndexReferences,
    reference_parts,
    word_forms,
)
from icd10_codes.knowledge_base import KnowledgeBase
from icd10_codes.retriever import (
    CodeBook,
    Match,
    Retriever,
    SearchResult,
    SearchResultWithSiblings,
    singular,
    words_needed,
)

# A subterm that gives the code for its parent term with no more detail: "Cancer" has no code
# of its own, only "Cancer, unspecified site".
UNSPECIFIED_SUBTERMS = frozenset({"unspecified", "unspecified site"})
MAX_WORD_FORMS = 64  # skip a term with more combinations of word forms than this

# Words that join a term's parts without changing its meaning. Unlike the English stop
# words, single letters ("Influenza, A") and "with"/"without" are kept. "My" and its like
# only turn up in queries.
JOINING_WORDS = frozenset(
    {"of", "the", "and", "or", "in", "to", "by", "for", "on", "an", "nos"}
    | {"my", "his", "her", "their", "your"}
)


def term_key(text: str) -> str:
    """Sorted words of a term or query, lower case, plurals made singular.

    "Gallstones" and "gallstone" give "gallstone", "cavities" and "cavity" give "cavity";
    words ending in -is, -us or -ss ("cholelithiasis", "calculus") keep their "s".
    """
    words = re.findall(r"\w+", text.lower())
    return " ".join(sorted({singular(w) for w in words if w not in JOINING_WORDS}))


# What each row of index-words.parquet is: a term that stands for another one ("cut, see
# also Laceration"), or a word with its other forms in an Index title ("uterus, uterine").
TERM_KIND = "term"
FORM_KIND = "form"
# A form with two meanings: "cervical" is the cervix or the neck.
AMBIGUOUS_FORMS = frozenset({"cervical"})
# Forms of one word are close in length ("testis, testicular"); "lumbar, lumbosacral"
# are two places.
MAX_FORM_LENGTH_GAP = 4
MIN_VERB_LENGTH = 4
MAX_REWORDED_WORDS = 8
MIN_PART_LENGTH = 3  # letters in each half of a word split in two
# Swapping one of these for another changes what is being looked up: "Charcot's syndrome"
# and "Charcot's disease" have different codes.
GENERIC_TARGETS = frozenset({"condition", "disease", "disorder", "syndrome"})
CATEGORY_LENGTH = 3
# The drug table's optional words for how an animal hurts someone: "Spider (bite) (venom)".
BITE_WORDS = frozenset({"bite", "sting"})
VENOM = "Venom, venomous"
SYNDROME = "Syndrome"
DISEASE = "Disease, diseased"
NEC = re.compile(r"\bNEC\b")


def _default_billable(
    code: str, billable: list[str], descriptions: dict[str, str], about: str = ""
) -> str | None:
    """The code itself if billable, else the one code under it that adds no detail.

    Codes that need a word that says so (a later encounter, an open fracture, an assault,
    remission; see retriever.NEEDS_A_WORD) are set aside first. Of the rest it
    is the only one left, or the one that says "unspecified" most often: S72.00- (fracture
    of neck of femur) becomes S72.009A, "unspecified part of neck of unspecified femur".
    When codes tie, the one that names what the term is about wins: M79.67- holds both
    "Pain in unspecified foot" and "Pain in unspecified toe(s)". None when they still tie.
    """
    if code in descriptions:
        return code
    start = bisect.bisect_left(billable, code)
    children = []
    for candidate in billable[start:]:
        if not candidate.startswith(code):
            break
        children.append(candidate)
    unspecified = [c for c in children if "unspecified" in descriptions[c].lower()]
    if len(unspecified) == 1:
        return unspecified[0]
    usual = [c for c in children if not words_needed(descriptions[c])]
    if len(usual) == 1:
        return usual[0]
    counts = {c: descriptions[c].lower().count("unspecified") for c in usual}
    most = max(counts.values(), default=0)
    best = [c for c, n in counts.items() if n == most]
    if len(best) > 1 and about:
        words = set(term_key(about).split())
        best = [c for c in best if words <= set(term_key(descriptions[c]).split())]
    return best[0] if most > 0 and len(best) == 1 else None


class Layer(IntEnum):
    """Where a key comes from, the surest first.

    Each layer fills only the gaps of the ones before it: it never replaces or blocks a
    key of an earlier one.
    """

    OWN_CODE = 0  # the words of a term with a code
    INCLUSION_TERM = 1  # a tabular inclusion term: "Snapping knee", under M23.8
    REFERENCE = 2  # the words of a term with a "see"
    DRUG_TABLE = 3  # the Table of Drugs and Chemicals: "Poisoning, Heroin"
    MODIFIER = 4  # those words plus an optional one: "Infection, urinary (tract)"
    WORD_FORM = 5  # other forms of its words, or the parent of an "unspecified site"
    SEE_ALSO_ONLY = 6  # the words of a term with only a "see also"


def _other_forms(titles: list[str]) -> list[str]:
    """The term written with each form of its words.

    "Infarct, infarction" > "myocardium, myocardial" gives "Infarction myocardial" among
    others. Empty when no title has other forms, or too many do.
    """
    forms = [word_forms(t) for t in titles]
    if not 1 < math.prod(len(f) for f in forms) <= MAX_WORD_FORMS:
        return []
    return [" ".join(words) for words in itertools.product(*forms)]


def _participles(noun: str) -> set[str]:
    """How a main term is said of a body part: "sprain" gives "sprained".

    "Dislocation" gives "dislocated". Made by spelling rules alone, so some aren't words;
    those match nothing.
    """
    if noun.endswith("ation"):
        return {f"{noun[:-3]}ed"}
    noun = noun.removesuffix("ment")  # "detachment", "detached"
    if noun.endswith("e"):
        return {f"{noun}d"}
    if noun.endswith("ion") or len(noun) < MIN_VERB_LENGTH:
        return set()
    return {f"{noun}ed"}


def build_index_words(entries: pl.DataFrame) -> pl.DataFrame:
    """Columns words, replacement and kind: how to reword a query no Index term matches.

    - "term": a term with no code that points to another one, both as term_key. "Cut" says
      "see also Laceration", so "cut finger" can be looked up as "laceration finger".
    - "form": a word and another form of it from one title. "Uterus, uteri, uterine" lets
      "uterine pain" find "Pain, uterus". A main term also gets its participle:
      "sprained wrist" finds "Sprain, wrist".
    """
    references = IndexReferences(entries)
    terms: dict[str, dict[str, None]] = {}
    forms: dict[str, dict[str, None]] = {}
    participles: dict[str, str] = {}
    for titles, code, see, see_also in entries.select(
        "titles", CODE_COLUMN, "see", "see_also"
    ).iter_rows():
        for title in titles:
            words = [term_key(f) for f in word_forms(title)]
            for word, other in itertools.permutations(words, 2):
                if (
                    word != other
                    and abs(len(word) - len(other)) <= MAX_FORM_LENGTH_GAP
                    and not {word, other} & AMBIGUOUS_FORMS
                ):
                    forms.setdefault(word, {})[other] = None
        noun = term_key(main_term_name(titles[0]))
        if " " not in noun:
            for participle in _participles(noun):
                participles[participle] = noun
        reference = see or see_also
        # Deeper terms are mostly about one body site or cause, not a way to say a word.
        if code or len(titles) > 2 or not references.leads_somewhere(reference):
            continue
        target = term_key(" ".join(reference_parts(reference)))
        for first in {main_term_name(titles[0]), *word_forms(titles[0])}:
            words = term_key(" ".join([first, *titles[1:]]))
            if words != target and target not in GENERIC_TARGETS:
                terms.setdefault(words, {})[target] = None
    for participle, noun in participles.items():
        # The Index's own word goes first: "swollen" is a term, "infected" a listed form.
        if participle not in terms:
            forms.setdefault(participle, {noun: None})
    rows = [
        (words, replacement, kind)
        for kind, table in ((TERM_KIND, terms), (FORM_KIND, forms))
        for words, replacements in sorted(table.items())
        for replacement in replacements
    ]
    return pl.DataFrame(
        rows,
        schema={"words": pl.String, "replacement": pl.String, "kind": pl.String},
        orient="row",
    )


def build_index_defaults(
    entries: pl.DataFrame,
    codes: pl.DataFrame,
    held_out: frozenset[str] | set[str] = frozenset(),
    inclusion_terms: pl.DataFrame | None = None,
    drugs: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Columns key, ICD10-CM-CODE and term: one default code per unambiguous key.

    entries come from read_index_entries and read_neoplasm_entries, inclusion_terms from
    read_tabular_inclusion_terms, drugs from read_drug_entries.
    """
    descriptions = dict(zip(codes[CODE_COLUMN], codes["description"], strict=True))
    billable = sorted(descriptions)
    held_out_keys = {term_key(t) for t in held_out}

    layers: dict[Layer, dict[str, dict[str, str]]] = {layer: {} for layer in Layer}

    # "Hypertensive urgency" says "see Hypertension", but a code has that very name.
    named = {term_key(text): code for code, text in descriptions.items()}

    def add(layer: Layer, text: str, code: str, label: str) -> None:
        key = term_key(text)
        if layer > Layer.INCLUSION_TERM and named.get(key, code) != code:
            return
        if key and key not in held_out_keys:
            layers[layer].setdefault(key, {}).setdefault(code, label)

    if inclusion_terms is not None:
        for term, raw in inclusion_terms.select("term", CODE_COLUMN).iter_rows():
            # A note on a whole category doesn't say which of its codes is the default.
            if raw not in descriptions and len(raw) == CATEGORY_LENGTH:
                continue
            default = _default_billable(raw, billable, descriptions)
            if default and term.lower() not in held_out:
                add(Layer.INCLUSION_TERM, term, default, term)

    def add_entries(table: pl.DataFrame, layer: Layer | None = None) -> None:
        references = IndexReferences(table)
        for row in table.select(
            "term", CODE_COLUMN, "see", "see_also", "lookup", "titles", "modifiers"
        ).iter_rows():
            add_entry(references, layer, *row)

    def add_entry(
        references: IndexReferences,
        layer: Layer | None,
        term: str,
        code: str | None,
        see: str | None,
        see_also: str | None,
        lookup: str,
        titles: list[str],
        modifiers: list[str],
    ) -> None:
        if term.lower() in held_out:
            return
        target = code or references.code_for(
            see or see_also or "", titles[-1] if len(titles) > 1 else ""
        )
        default = target and _default_billable(
            target, billable, descriptions, titles[-1]
        )
        if not default:
            return
        own = layer or (
            Layer.OWN_CODE if code else Layer.REFERENCE if see else Layer.SEE_ALSO_ONLY
        )
        if own is Layer.SEE_ALSO_ONLY:
            for text in (term, lookup):
                add(own, text, default, term)
            return
        names = titles[2:] if titles[1:2] == [VENOM] else titles[1:]
        if layer is Layer.DRUG_TABLE and names:
            # "Spider (bite) (venom)", or "Venom, venomous (bite) (sting)" > "scorpion".
            bite_layer = layer if names == titles[1:] else Layer.WORD_FORM
            for bite in BITE_WORDS.intersection(modifiers):
                add(bite_layer, " ".join([*names, bite]), default, f"{term} ({bite})")
        # A syndrome is often said without the word: "dry eye", "carpal tunnel".
        # So is a disease named after someone: "Alzheimer's".
        if len(titles) == 2 and (
            (titles[0] == SYNDROME and " " in titles[1])
            or (titles[0] in (SYNDROME, DISEASE) and titles[1].endswith("'s"))
        ):
            add(Layer.SEE_ALSO_ONLY, titles[1], default, term)
        # NEC ("not elsewhere classified") is a note to coders: "Poisoning, opioid NEC".
        others = [NEC.sub("", t) for t in (term, lookup) if NEC.search(t)]
        others += _other_forms(titles)
        if titles[-1].lower() in UNSPECIFIED_SUBTERMS:
            others.append(lookup.removesuffix(titles[-1]))
        for texts, own_layer, modifier_layer in (
            ([term, lookup], own, Layer.MODIFIER),
            (others, Layer.WORD_FORM, Layer.WORD_FORM),
        ):
            for text in texts:
                add(own_layer, text, default, term)
                for modifier in modifiers:
                    label = f"{term} ({modifier})"
                    add(modifier_layer, f"{text} {modifier}", default, label)

    add_entries(entries)
    if drugs is not None:
        add_entries(drugs, Layer.DRUG_TABLE)

    found: dict[str, dict[str, str]] = {}
    for layer in Layer:
        for key, by_code in layers[layer].items():
            found.setdefault(key, by_code)
    rows = [
        (key, *next(iter(by_code.items())))
        for key, by_code in sorted(found.items())
        if len(by_code) == 1
    ]
    return pl.DataFrame(
        rows,
        schema={"key": pl.String, CODE_COLUMN: pl.String, "term": pl.String},
        orient="row",
    )


class DefaultFirstRetriever:
    """Wraps a retriever: when a query's words match an Index term, its code goes first.

    The words as typed are tried before the wrapped retriever's correction of them, so the
    Index's own "Attack, heart" decides before the everyday word list does. The rest of the
    results keep the wrapped retriever's order. The default result's matched_text is the
    Index term, with " (CDC Index default)" after it.
    """

    SUFFIX = " (CDC Index default)"

    def __init__(
        self,
        inner: Retriever,
        kb: KnowledgeBase,
        defaults: pl.DataFrame,
        words: pl.DataFrame | None = None,
    ) -> None:
        self._inner = inner
        self._terms: dict[frozenset[str], list[frozenset[str]]] = defaultdict(list)
        self._forms: dict[str, list[str]] = defaultdict(list)
        for said, replacement, kind in words.iter_rows() if words is not None else ():
            if kind == TERM_KIND:
                target = frozenset(replacement.split())
                self._terms[frozenset(said.split())].append(target)
            else:
                self._forms[said].append(replacement)
        self._book = CodeBook(kb)
        self._descriptions = {
            frozenset(term_key(text).split())
            for text in self._book.descriptions.values()
        }
        self._defaults = {
            key: (code, term)
            for key, code, term in defaults.select(
                "key", CODE_COLUMN, "term"
            ).iter_rows()
            if code in self._book.descriptions
        }

    @property
    def name(self) -> str:
        return self._inner.name

    def correct_query(self, query: str) -> str:
        return self._inner.correct_query(query)

    def default_for(self, query: str) -> tuple[str, str] | None:
        """The (code, Index term) that the query's words match, if any.

        Words are tried as typed, then corrected, then with a term the Index points
        elsewhere swapped for its target ("cut finger" as "laceration finger"), then with
        one word in another of its forms ("testicular" as "testis"), split in two or two
        joined ("collarbone" as "collar bone"). Two kinds of query aren't reworded: a
        code's own description, which the wrapped retriever finds, and a long one, such as
        a sentence from a note, since the rewordings multiply with each word.
        """
        typed = frozenset(term_key(query).split())
        corrected = frozenset(term_key(self.correct_query(query)).split())
        tried = list(dict.fromkeys((typed, corrected)))
        if len(typed) > MAX_REWORDED_WORDS or not self._descriptions.isdisjoint(tried):
            return self._match(tried)
        tried += [new for words in tried for new in self._with_targets(words)]
        formed = [new for words in tried for new in self._with_other_forms(words)]
        # "Bruised knee" is "bruise knee", and "Bruise" says "see Contusion". Here too, a
        # rewording that only drops words loses what they said.
        swapped = [new for words in formed for new in self._with_targets(words)]
        tried += formed
        tried += [new for new in swapped if not (new < typed or new < corrected)]
        return self._match(tried)

    def _match(self, tried: list[frozenset[str]]) -> tuple[str, str] | None:
        for words in tried:
            found = self._defaults.get(" ".join(sorted(words)))
            if found is not None:
                return found
        return None

    def _with_targets(self, words: frozenset[str]) -> Iterator[frozenset[str]]:
        for size in (2, 1):  # the longer term first: "benign tumor" before "tumor"
            for said in itertools.combinations(sorted(words), size):
                for target in self._terms.get(frozenset(said), ()):
                    # A swap that only drops words loses what they said: "Urgency,
                    # hypertensive" says "see Hypertension".
                    if not target <= words:
                        yield (words - frozenset(said)) | target

    def _with_other_forms(self, words: frozenset[str]) -> Iterator[frozenset[str]]:
        for word in sorted(words):
            for other in self._forms.get(word, ()):
                yield (words - {word}) | {other}
        # One word as two, and two as one: "collarbone" is "collar bone" in the Index, and
        # "bed wetting" is "bedwetting".
        for word in sorted(words):
            for i in range(MIN_PART_LENGTH, len(word) - MIN_PART_LENGTH + 1):
                yield (words - {word}) | {word[:i], word[i:]}
        for pair in itertools.permutations(sorted(words), 2):
            yield (words - set(pair)) | {"".join(pair)}

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        results = self._inner.search(query, top_k)
        found = self.default_for(query)
        if found is None or top_k <= 0:
            return results
        code, term = found
        return self._book.put_first(results, code, term + self.SUFFIX, top_k)

    def search_with_siblings(
        self, query: str, top_k: int = 5
    ) -> list[SearchResultWithSiblings]:
        return self._book.with_siblings(self.search(query, top_k))

    def is_good_match(self, query: str, top: Match) -> bool:
        """True for an Index default: all of the query's words matched its term."""
        return top.matched_text.endswith(self.SUFFIX) or self._inner.is_good_match(
            query, top
        )

    def save(self, directory: Path) -> None:
        self._inner.save(directory)
