"""The Streamlit demo page, driven headless with Streamlit's AppTest."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).parents[1] / "demo" / "streamlit_app.py"


@pytest.fixture()
def app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    return at


def test_page_opens_with_the_disclaimer_and_no_results(app: AppTest) -> None:
    assert not app.exception
    assert "not medical coding advice" in app.warning[0].value
    assert app.info and "Type a phrase" in app.info[0].value
    assert not app.subheader


def test_a_search_lists_codes_with_notes(app: AppTest) -> None:
    app.text_input[0].input("copd").run()
    assert not app.exception
    assert app.subheader[0].value.startswith("1. J44.9")
    assert any("chronic obstructive pulmonary disease" in m.value for m in app.markdown)
    assert len(app.subheader) == 5


def test_the_results_slider_sets_how_many(app: AppTest) -> None:
    app.slider[0].set_value(2)
    app.text_input[0].input("broken wrist").run()
    assert len(app.subheader) == 2


def test_a_stray_word_gives_no_good_match_until_asked(app: AppTest) -> None:
    app.text_input[0].input("concert tickets").run()
    assert not app.subheader
    assert any("No good match" in i.value for i in app.info)
    app.toggle[0].set_value(True).run()
    assert app.subheader


def test_a_phrase_with_no_shared_words_says_so(app: AppTest) -> None:
    app.text_input[0].input("zzzz qqqq").run()
    assert not app.subheader
    assert any("No codes" in m.value for m in app.markdown)
