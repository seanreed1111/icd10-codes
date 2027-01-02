"""A small Streamlit page for trying the ICD-10-CM code lookup in a browser.

Run it from the repository root:

    uv run --group demo streamlit run demo/streamlit_app.py

It uses the same search as `icd10-search` (BM25, the CDC Index default, everyday words and
typo fixes), loaded once per server process. It is a demo, not a coding tool: every code
it shows is a suggestion for a person to check.
"""

from datetime import date

import streamlit as st

from icd10_codes.cli import no_good_match, release_warning
from icd10_codes.guidance import GuidanceIndex, with_dot
from icd10_codes.index_cache import load_retriever
from icd10_codes.retriever import Retriever
from icd10_codes.settings import Settings

DISCLAIMER = (
    "**Demo only, not medical coding advice.** This page suggests ICD-10-CM codes for a "
    "phrase so you can see how the search works. It can be wrong. Only a qualified "
    "coder, using the full ICD-10-CM guidelines and the patient's record, should assign "
    "a code. Don't type patient names or other personal details."
)
EXAMPLES = ("type 2 diabetes", "COPD", "broken wrist", "strep throat", "pink eye")
REPO_URL = "https://github.com/seanreed1111/icd10-codes"


@st.cache_resource(show_spinner="Loading the search index…")
def load_search() -> tuple[Retriever, GuidanceIndex]:
    settings = Settings()
    guidance = GuidanceIndex.from_files(
        settings.notes_path, settings.seventh_characters_path
    )
    return load_retriever(settings), guidance


def main() -> None:
    settings = Settings()
    st.set_page_config(page_title="ICD-10-CM code lookup (demo)", page_icon="🔎")
    st.title("ICD-10-CM code lookup")
    st.caption(
        f"Demo of [icd10-codes]({REPO_URL}) on the CDC ICD-10-CM "
        f"{settings.release_info.label} code set."
    )
    st.warning(DISCLAIMER)
    warning = release_warning(settings.release_info, date.today())
    if warning:
        st.error(warning)

    retriever, guidance = load_search()
    query = st.text_input(
        "Describe a condition",
        placeholder="for example: " + ", ".join(EXAMPLES),
        max_chars=200,
    ).strip()
    top_k = st.slider("Results", min_value=1, max_value=10, value=5)
    if not query:
        st.info("Type a phrase above, such as " + ", ".join(f'"{e}"' for e in EXAMPLES))
        return

    corrected = retriever.correct_query(query)
    if corrected != query:
        st.write(f'Searched for **"{corrected}"** (from "{query}")')
    results = retriever.search_with_siblings(query, top_k=top_k)
    if not results:
        st.write("No codes share a word with that phrase.")
        return
    if not retriever.is_good_match(query, results[0]):
        st.info(no_good_match(query))
        if not st.toggle("Show the closest codes anyway"):
            return
    for r in results:
        st.subheader(f"{r.rank}. {with_dot(r.code)}  {r.description}")
        if r.matched_text != r.description:
            st.caption(f"Matched: {r.matched_text}")
        found = guidance.for_code(r.code)
        with st.expander(f"Coding notes and the other codes in {r.category_code}"):
            if found.seventh_character is not None:
                s = found.seventh_character
                st.markdown(f"- **7th character {s.character}:** {s.meaning}")
            for note in found.notes:
                st.markdown(f"- **{note.label}** ({note.source}): {note.note}")
            if not found.notes and found.seventh_character is None:
                st.markdown("- No coding notes for this code.")
            st.markdown(
                "\n".join(
                    f"- {'**' if s['code'] == r.code else ''}{with_dot(s['code'])} "
                    f"{s['description']}{'**' if s['code'] == r.code else ''}"
                    for s in r.siblings
                )
            )


main()
