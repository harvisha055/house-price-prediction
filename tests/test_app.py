"""Smoke tests: every page of the Streamlit app renders without exceptions."""
from pathlib import Path

import pytest

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")

PAGES = ["dashboard", "predict", "scenarios", "properties", "batch", "analytics", "model", "api_docs", "about"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, temp_db, bundle):
    from core.data import generate_dataset
    temp_db.seed_demo(bundle, generate_dataset(), n=15)
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    at.switch_page(f"views/{page}.py").run()
    assert not at.exception, [e.value for e in at.exception]


def test_predict_profile_and_deal(temp_db):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page("views/predict.py").run()
    seg = next(s for s in at.get("segmented_control") if s.label == "Quick profile")
    seg.set_value("Luxury villa").run()
    assert not at.exception
    assert at.session_state["p_property_type"] == "Villa"
    at.number_input(key="p_asking").set_value(900.0).run()
    assert not at.exception
    assert any("Overpriced" in m.value for m in at.markdown)
