"""Everyday words and abbreviations rewritten into the words the code set uses.

People type "COPD", "gallstones" or "strep throat"; the code descriptions and the CDC
Alphabetic Index say "chronic obstructive pulmonary disease", "cholelithiasis" and
"streptococcal pharyngitis". LayTermRetriever rewrites those words in a query before
searching, so both the text search and the CDC Index default lookup see the medical term.

LAY_TERMS was written by hand from general knowledge of common clinical abbreviations and
lay names. It was not generated from the lookup benchmark, but its author had seen the
benchmark's everyday phrases, so the everyday score is not a fair test of it (see
README.md, "Everyday words and abbreviations"). Entries that could mean two different
things ("MS", "PE", "ED", "CP") are left out. Keys are lower case; a match is a whole word
or phrase, longest first, and is replaced by its medical wording.
"""

import re
from pathlib import Path

from icd10_codes.retriever import (
    Match,
    Retriever,
    SearchResult,
    SearchResultWithSiblings,
)

LAY_TERMS: dict[str, str] = {
    # Abbreviations
    "a-fib": "atrial fibrillation",
    "acl": "anterior cruciate ligament of knee",
    "adhd": "attention-deficit hyperactivity disorder",
    "afib": "atrial fibrillation",
    "aki": "acute kidney failure",
    "bph": "benign prostatic hyperplasia",
    "c diff": "clostridium difficile",
    "cad": "coronary artery disease",
    "chf": "congestive heart failure",
    "ckd": "chronic kidney disease",
    "copd": "chronic obstructive pulmonary disease",
    "cva": "stroke",
    "dvt": "deep vein thrombosis",
    "gerd": "gastro-esophageal reflux disease",
    "hep a": "hepatitis a",
    "hep b": "hepatitis b",
    "hep c": "hepatitis c",
    "htn": "hypertension",
    "ibs": "irritable bowel syndrome",
    "ocd": "obsessive-compulsive disorder",
    "osa": "obstructive sleep apnea",
    "pcos": "polycystic ovarian syndrome",
    "pms": "premenstrual tension syndrome",
    "pna": "pneumonia",
    "ptsd": "post-traumatic stress disorder",
    "rsv": "respiratory syncytial virus",
    "sob": "shortness of breath",
    "t1dm": "type 1 diabetes mellitus",
    "t2dm": "type 2 diabetes mellitus",
    "tia": "transient cerebral ischemic attack",
    "tmj": "temporomandibular joint disorder",
    "uri": "acute upper respiratory infection",
    "uti": "urinary tract infection",
    # Everyday names
    "aching": "pain",
    "acid reflux": "gastro-esophageal reflux disease",
    "alcoholism": "alcohol dependence",
    "athlete's foot": "tinea pedis",
    "bad breath": "halitosis",
    "bedsore": "pressure ulcer",
    "belly": "abdominal",
    "bird flu": "avian influenza",
    "bladder infection": "cystitis",
    "blood clot in leg": "deep vein thrombosis of leg",
    "blood clot in lung": "pulmonary embolism",
    "blood clot in the leg": "deep vein thrombosis of leg",
    "blood clot in the lung": "pulmonary embolism",
    "bloody nose": "epistaxis",
    "blood poisoning": "sepsis",
    "blurry": "blurred",
    "broken": "fracture",
    "cancer": "malignant neoplasm",
    "cancer in situ": "carcinoma in situ",
    "cat bite": "bitten by cat",
    "cervical cancer": "malignant neoplasm of cervix",
    "cervical cancer in situ": "carcinoma in situ of cervix",
    "chickenpox": "varicella",
    "cold sore": "herpes labialis",
    "cold sores": "herpes labialis",
    "common cold": "nasopharyngitis",
    "crossed eyes": "strabismus",
    "dizzy": "dizziness",
    "dog bite": "bitten by dog",
    "ear infection": "otitis media",
    "earwax": "impaction of cerumen",
    "earwax buildup": "impaction of cerumen",
    "enlarged prostate": "benign prostatic hyperplasia",
    "eye socket": "orbit",
    "farsighted": "hypermetropia",
    "flat feet": "flat foot",
    "flu": "influenza",
    "flu shot": "encounter for immunization",
    "flu vaccine": "encounter for immunization",
    "frozen shoulder": "adhesive capsulitis",
    "gallstone": "cholelithiasis",
    "gallstones": "cholelithiasis",
    "genital warts": "anogenital warts",
    "golfer's elbow": "medial epicondylitis",
    "gum disease": "periodontal disease",
    "hardening of the arteries": "atherosclerosis",
    "heart attack": "myocardial infarction",
    "heel spur": "calcaneal spur",
    "herniated disc": "intervertebral disc displacement",
    "high blood pressure": "hypertension",
    "high blood sugar": "hyperglycemia",
    "high cholesterol": "hypercholesterolemia",
    "history of smoking": "history of nicotine dependence",
    "hives": "urticaria",
    "hurts": "pain",
    "ingrown": "ingrowing",
    "irregular heartbeat": "arrhythmia",
    "itchy": "itching",
    "itchy skin": "pruritus",
    "jock itch": "tinea cruris",
    "kidney stone": "calculus of kidney",
    "kidney stones": "calculus of kidney",
    "lazy eye": "amblyopia",
    "lockjaw": "tetanus",
    "low blood sugar": "hypoglycemia",
    "low testosterone": "testicular hypofunction",
    "low thyroid": "hypothyroidism",
    "low vitamin": "vitamin deficiency",
    "lower back pain": "low back pain",
    "metastatic cancer": "secondary malignant neoplasm of unspecified site",
    "mini stroke": "transient cerebral ischemic attack",
    "mono": "infectious mononucleosis",
    "morning sickness": "hyperemesis gravidarum",
    "mouth ulcer": "oral mucosa ulcer",
    "nearsighted": "myopia",
    "nosebleed": "epistaxis",
    "opioid addiction": "opioid dependence",
    "overactive thyroid": "hyperthyroidism",
    "overdose": "poisoning",
    "painful periods": "dysmenorrhea",
    "pee": "urine",
    "pinworm": "enterobiasis",
    "poop": "feces",
    "pressure sore": "pressure ulcer",
    "pulled": "strain",
    "pulled muscle": "muscle strain",
    "quit smoking": "tobacco abuse counseling",
    "ringing in ears": "tinnitus",
    "ringing in the ears": "tinnitus",
    "scraped": "abrasion",
    "secondhand smoke": "passive smoking",
    "sinus infection": "sinusitis",
    "skin cancer": "unspecified malignant neoplasm of skin",
    "skinned": "abrasion",
    "slipped disc": "intervertebral disc displacement",
    "sore throat": "pharyngitis",
    "stomach flu": "intestinal flu",
    "stomach ulcer": "gastric ulcer",
    "smoking cessation": "tobacco abuse counseling",
    "stop smoking": "tobacco abuse counseling",
    "strep throat": "streptococcal pharyngitis",
    "stye": "hordeolum",
    "swollen lymph": "enlarged lymph",
    "tailbone": "coccyx",
    "tennis elbow": "lateral epicondylitis",
    "throwing up": "vomiting",
    "toenail": "nail",
    "tooth decay": "dental caries",
    "trouble": "difficulty",
    "trouble sleeping": "insomnia",
    "tummy": "abdominal",
    "twisted ankle": "sprain of ankle",
    "twisted knee": "sprain of knee",
    "tylenol": "acetaminophen",
    "underactive thyroid": "hypothyroidism",
    "yeast infection": "candidiasis",
}

# Words that mean this only when they are the whole query. Inside a longer one they can be
# about something else: "passive smoking", "smoking during pregnancy".
_INSECT_BITE = "bitten or stung by nonvenomous insect and other nonvenomous arthropods"
WHOLE_QUERY_TERMS: dict[str, str] = {
    "bug bite": _INSECT_BITE,
    "flea bite": _INSECT_BITE,
    "insect bite": _INSECT_BITE,
    "mosquito bite": _INSECT_BITE,
    "tick bite": _INSECT_BITE,
    "cavities": "dental caries",
    "cavity": "dental caries",
    "overdose": "drug poisoning",
    "smoking": "nicotine dependence",
}

# Every word of both lists. Typo correction leaves them alone: "hurts" isn't "hurst".
EVERYDAY_WORDS = frozenset(
    word
    for phrase in (*LAY_TERMS, *WHOLE_QUERY_TERMS)
    for word in re.findall(r"\w+", phrase)
)

_PATTERN = re.compile(
    r"(?<![\w'-])("
    + "|".join(re.escape(k) for k in sorted(LAY_TERMS, key=len, reverse=True))
    + r")(?![\w'-])",
    re.IGNORECASE,
)


def rewrite_lay_terms(query: str) -> str:
    """Replace every listed word or phrase in the query with its medical wording."""
    whole = WHOLE_QUERY_TERMS.get(" ".join(query.lower().split()))
    if whole is not None:
        return whole
    return _PATTERN.sub(lambda m: LAY_TERMS[m.group(1).lower()], query)


class LayTermRetriever:
    """Wraps a retriever: fixes typos, rewrites everyday words, then searches.

    Typos are fixed first, with the wrapped retriever's corrector, so "stmoach flu" becomes
    "stomach flu" and then "intestinal flu". correct_query returns the query that is
    searched, so icd10-search reports 'Searched for "chronic obstructive pulmonary
    disease"' for "COPD".
    """

    def __init__(self, inner: Retriever) -> None:
        self._inner = inner

    @property
    def name(self) -> str:
        return self._inner.name

    def correct_query(self, query: str) -> str:
        return rewrite_lay_terms(self._inner.correct_query(query))

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        return self._inner.search(self.correct_query(query), top_k)

    def search_with_siblings(
        self, query: str, top_k: int = 5
    ) -> list[SearchResultWithSiblings]:
        return self._inner.search_with_siblings(self.correct_query(query), top_k)

    def is_good_match(self, query: str, top: Match) -> bool:
        return self._inner.is_good_match(self.correct_query(query), top)

    def save(self, directory: Path) -> None:
        self._inner.save(directory)
