from core.ml import explain, predict_one, value_boosters
from core.report import property_report


def test_property_crud(temp_db, bundle, house):
    db = temp_db
    res = predict_one(bundle, house)
    code = db.next_code()
    db.upsert_property(code, "Test Flat", house, res, locality="Satellite", asking_price=70)
    assert db.count_properties() == 1
    rec = db.get_property(code)
    assert rec["title"] == "Test Flat" and rec["deal_verdict"] == "Good deal"
    db.upsert_property(code, "Renamed", house, res, locality="Satellite")  # update, not duplicate
    rec = db.get_property(code)
    assert db.count_properties() == 1 and rec["title"] == "Renamed" and rec["deal_verdict"] is None
    assert len(db.history(code)) == 2
    db.delete_property(code)
    assert db.count_properties() == 0


def test_seed_demo(temp_db, bundle):
    from core.data import generate_dataset
    assert temp_db.seed_demo(bundle, generate_dataset(), n=10) == 10
    assert temp_db.seed_demo(bundle, generate_dataset(), n=10) == 0  # only seeds an empty database
    assert temp_db.list_properties()["deal_verdict"].notna().all()


def test_pdf_report(bundle, house):
    res = predict_one(bundle, house)
    boosters, improved = value_boosters(bundle, house)
    pdf = property_report("Test", "PROP-1", house, res, explain(bundle, house), boosters, improved, bundle["meta"],
                          120, "Overpriced")
    assert pdf[:4] == b"%PDF" and len(pdf) > 2000
