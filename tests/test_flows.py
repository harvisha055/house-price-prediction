"""End-to-end UI flows driven through Streamlit's AppTest."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app(page: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.switch_page(f"views/{page}.py").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def test_save_valuation_creates_record(temp_db):
    at = _app("predict")
    at.text_input(key="p_name").set_value("Flow Test Flat").run()
    at.text_input(key="p_code").set_value("PROP-7777").run()
    at.number_input(key="p_asking").set_value(70.0).run()
    _button(at, "Save to records").click().run()
    assert not at.exception
    rec = temp_db.get_property("PROP-7777")
    assert rec and rec["title"] == "Flow Test Flat" and rec["deal_verdict"] == "Good deal"


def test_edit_loads_property_into_valuation(temp_db, bundle, starter):
    from core.ml import predict_one
    temp_db.upsert_property("PROP-5555", "Edit Me", starter, predict_one(bundle, starter), locality="Baner",
                            asking_price=50)
    at = _app("properties")
    _button(at, "Edit / re-value").click().run()
    assert not at.exception
    assert at.session_state["p_name"] == "Edit Me"
    assert at.session_state["p_area_sqft"] == 650
    assert at.session_state["p_asking"] == 50.0


def test_delete_property(temp_db, bundle, house):
    from core.ml import predict_one
    temp_db.upsert_property("PROP-4444", "Delete Me", house, predict_one(bundle, house))
    at = _app("properties")
    _button(at, "Yes, delete").click().run()
    assert not at.exception
    assert temp_db.get_property("PROP-4444") is None


def test_batch_save(temp_db):
    at = _app("batch")
    _button(at, "Save all 20 properties to records").click().run()
    assert not at.exception
    assert temp_db.count_properties() == 20


def test_retrain(temp_db, monkeypatch, tmp_path):
    import core.ml as ml
    monkeypatch.setattr(ml, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(ml, "MODEL_FILE", tmp_path / "model.joblib")
    monkeypatch.setattr(ml, "MODEL_META", tmp_path / "metadata.json")
    at = _app("model")
    _button(at, "Retrain now").click().run()
    assert not at.exception
    assert (tmp_path / "model.joblib").exists()
