import pandas as pd
import pytest

from core.ml import (deal_for, explain, predict, predict_one, segment_probabilities, sensitivity, value_boosters,
                     what_if)


def test_model_quality(bundle):
    meta = bundle["meta"]
    assert meta["r2"] > 0.90
    assert meta["cv_r2"] > 0.90
    assert meta["mape"] < 0.15
    assert meta["accuracy"] > 0.80
    assert meta["roc_auc"] > 0.90


def test_predict_one_fields(bundle, house):
    r = predict_one(bundle, house)
    assert set(r) == {"predicted_price", "price_low", "price_high", "price_per_sqft", "predicted_segment",
                      "segment_confidence"}
    assert r["price_low"] < r["predicted_price"] < r["price_high"]
    assert r["price_per_sqft"] == pytest.approx(r["predicted_price"] * 1e5 / house["area_sqft"], rel=0.01)
    assert 0 <= r["segment_confidence"] <= 1


def test_known_predictions(bundle, house, villa, starter):
    assert predict_one(bundle, house)["predicted_price"] == pytest.approx(87.9, abs=1.0)
    assert predict_one(bundle, villa)["predicted_segment"] == "Premium"
    assert predict_one(bundle, starter)["predicted_segment"] == "Budget"


def test_bigger_is_more_expensive(bundle, house):
    curve = what_if(bundle, house, "area_sqft", [600, 1000, 1500, 2500, 4000])
    assert curve["price"].is_monotonic_increasing


def test_older_and_farther_is_cheaper(bundle, house):
    assert what_if(bundle, house, "age_years", [0, 10, 20, 40])["price"].is_monotonic_decreasing
    assert what_if(bundle, house, "distance_to_center_km", [2, 10, 20, 40])["price"].is_monotonic_decreasing


def test_city_premium(bundle, house):
    ahd = predict_one(bundle, dict(house, city="Ahmedabad"))["predicted_price"]
    mum = predict_one(bundle, dict(house, city="Mumbai"))["predicted_price"]
    assert mum > ahd + 40


def test_explanation_adds_up(bundle, house):
    contrib = explain(bundle, house)
    total = bundle["baseline"] + contrib.sum()
    assert total == pytest.approx(predict_one(bundle, house)["predicted_price"], abs=0.1)


def test_value_boosters(bundle, starter):
    table, improved = value_boosters(bundle, starter)
    assert not table.empty and (table["value_gain"] > 0).all()
    assert (table["net_gain"] == (table["value_gain"] - table["cost"]).round(1)).all()
    assert improved["predicted_price"] > predict_one(bundle, starter)["predicted_price"]


def test_no_boosters_for_fully_equipped_villa(bundle, villa):
    table, _ = value_boosters(bundle, villa)
    assert table.empty


def test_segment_probabilities_sum_to_one(bundle, house):
    p = segment_probabilities(bundle, house)
    assert list(p.index) == ["Budget", "Mid-range", "Premium"] and p.sum() == pytest.approx(1)


def test_batch_and_sensitivity(bundle, house):
    assert len(predict(bundle, pd.DataFrame([house] * 5))) == 5
    sens = sensitivity(bundle, house)
    assert sens.iloc[-1]["feature"] == "area_sqft"  # strongest driver


@pytest.mark.parametrize("asking,verdict", [(80, "Good deal"), (100, "Fair price"), (111, "Overpriced")])
def test_deal_verdict(asking, verdict):
    assert deal_for(asking, 100) == verdict
