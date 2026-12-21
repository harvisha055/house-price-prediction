import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_model_and_schema(client):
    assert client.get("/model").json()["best_classifier"]
    body = client.get("/schema").json()
    assert len(body["numeric"]) == 7 and len(body["categorical"]) == 5


def test_predict(client, house):
    r = client.post("/predict", json=house)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_price"] > 0 and body["deal_verdict"] is None
    assert body["predicted_segment"] in {"Budget", "Mid-range", "Premium"}


def test_predict_with_asking_price(client, house):
    body = client.post("/predict", json=dict(house, asking_price_lakh=200)).json()
    assert body["deal_verdict"] == "Overpriced"


def test_predict_rejects_invalid_input(client, house):
    assert client.post("/predict", json=dict(house, area_sqft=99999)).status_code == 422
    assert client.post("/predict", json=dict(house, city="Atlantis")).status_code == 422
    bad = dict(house)
    bad.pop("bedrooms")
    assert client.post("/predict", json=bad).status_code == 422


def test_batch(client, house, villa):
    r = client.post("/predict/batch", json={"houses": [house, villa]})
    assert r.status_code == 200 and r.json()["count"] == 2
    assert r.json()["valuations"][1]["predicted_segment"] == "Premium"


def test_explain(client, starter):
    body = client.post("/explain", json=starter).json()
    assert body["contributions"] and body["value_boosters"]
    assert body["value_after_profitable_upgrades"]["predicted_price"] >= body["valuation"]["predicted_price"]
