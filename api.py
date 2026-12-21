"""
EstateIQ REST API (FastAPI)
===========================
Run:   python -m uvicorn api:app --port 8000
Docs:  http://127.0.0.1:8000/docs   (interactive Swagger UI)
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from core import APP_NAME, __version__
from core.config import CATEGORICAL_FEATURES, FEATURES, LABELS, NUMERIC_FEATURES, get_logger
from core.ml import deal_for, explain, load_bundle, model_summary, predict, value_boosters

log = get_logger("api")
STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE["bundle"] = load_bundle()
    log.info("API started with model v%s", STATE["bundle"]["meta"].get("version"))
    yield


app = FastAPI(
    title=f"{APP_NAME} API",
    version=__version__,
    description="Estimate fair house prices (INR lakh), explain them, check deals and suggest value-adding upgrades.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class House(BaseModel):
    """One property's features. Ranges match the training data."""
    model_config = ConfigDict(json_schema_extra={"example": {
        "area_sqft": 1200, "bedrooms": 2, "bathrooms": 2, "age_years": 8, "floor": 4,
        "distance_to_center_km": 10, "parking_spaces": 1, "city": "Ahmedabad", "property_type": "Apartment",
        "furnishing": "Semi-Furnished", "gated_society": "Yes", "near_metro": "No", "asking_price_lakh": 95}})

    area_sqft: float = Field(ge=400, le=4000, description="Built-up area in square feet")
    bedrooms: int = Field(ge=1, le=6)
    bathrooms: int = Field(ge=1, le=5)
    age_years: int = Field(ge=0, le=40, description="Years since construction")
    floor: int = Field(ge=0, le=30, description="Floor number (0 = ground)")
    distance_to_center_km: float = Field(ge=1, le=40, description="Distance to the city centre (km)")
    parking_spaces: int = Field(ge=0, le=3)
    city: Literal["Ahmedabad", "Pune", "Hyderabad", "Bengaluru", "Mumbai"]
    property_type: Literal["Apartment", "Independent House", "Villa"]
    furnishing: Literal["Unfurnished", "Semi-Furnished", "Furnished"]
    gated_society: Literal["Yes", "No"]
    near_metro: Literal["Yes", "No"]
    asking_price_lakh: Optional[float] = Field(default=None, gt=0, le=5000,
                                               description="Optional asking price, enables the deal check")


class Valuation(BaseModel):
    predicted_price: float = Field(description="Fair value in INR lakh")
    price_low: float
    price_high: float
    price_per_sqft: float = Field(description="INR per square foot")
    predicted_segment: Literal["Budget", "Mid-range", "Premium"]
    segment_confidence: float
    deal_verdict: Optional[Literal["Good deal", "Fair price", "Overpriced"]] = None


class BatchRequest(BaseModel):
    houses: list[House] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    count: int
    valuations: list[Valuation]


class Contribution(BaseModel):
    feature: str
    label: str
    lakh: float


class Booster(BaseModel):
    action: str
    feature: str
    value_gain: float
    cost: float
    net_gain: float


class Explanation(BaseModel):
    valuation: Valuation
    baseline_price: float
    contributions: list[Contribution]
    value_boosters: list[Booster]
    value_after_profitable_upgrades: Valuation


def _bundle() -> dict:
    if "bundle" not in STATE:
        STATE["bundle"] = load_bundle()
    return STATE["bundle"]


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in df.to_dict("records")]


def _with_deal(rec: dict, asking: float | None) -> dict:
    rec["deal_verdict"] = deal_for(asking, rec["predicted_price"]) if asking else None
    return rec


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health", tags=["system"])
def health():
    meta = _bundle()["meta"]
    return {"status": "ok", "app": APP_NAME, "version": __version__, "model_version": meta.get("version"),
            "trained_at": meta.get("trained_at")}


@app.get("/model", tags=["system"])
def model_info():
    return model_summary(_bundle())


@app.get("/schema", tags=["system"])
def schema():
    return {
        "numeric": [{"name": f.name, "label": f.label, "min": f.min, "max": f.max, "unit": f.unit}
                    for f in NUMERIC_FEATURES],
        "categorical": [{"name": f.name, "label": f.label, "options": list(f.options)} for f in CATEGORICAL_FEATURES],
        "optional": [{"name": "asking_price_lakh", "label": "Asking price (INR lakh)"}],
    }


@app.post("/predict", response_model=Valuation, tags=["valuations"])
def predict_one(house: House):
    data = house.model_dump()
    res = _with_deal(_records(predict(_bundle(), {f: data[f] for f in FEATURES}))[0], house.asking_price_lakh)
    log.info("API /predict -> %.1f L (%s)", res["predicted_price"], res["predicted_segment"])
    return res


@app.post("/predict/batch", response_model=BatchResponse, tags=["valuations"])
def predict_batch(req: BatchRequest):
    df = pd.DataFrame([h.model_dump() for h in req.houses])
    recs = [_with_deal(r, h.asking_price_lakh) for r, h in zip(_records(predict(_bundle(), df)), req.houses)]
    log.info("API /predict/batch -> %s properties", len(recs))
    return {"count": len(recs), "valuations": recs}


@app.post("/explain", response_model=Explanation, tags=["valuations"])
def explain_one(house: House):
    b = _bundle()
    h = {f: house.model_dump()[f] for f in FEATURES}
    try:
        val = _with_deal(_records(predict(b, h))[0], house.asking_price_lakh)
        contrib = explain(b, h)
        boosters, improved = value_boosters(b, h)
    except Exception as exc:  # pragma: no cover - defensive
        log.exception("explain failed")
        raise HTTPException(500, f"Explanation failed: {exc}") from exc
    return {
        "valuation": val,
        "baseline_price": round(b["baseline"], 2),
        "contributions": [{"feature": k, "label": LABELS[k], "lakh": round(float(v), 2)} for k, v in contrib.items()],
        "value_boosters": [{"action": r["action"], "feature": r["feature"], "value_gain": float(r["value_gain"]),
                            "cost": float(r["cost"]), "net_gain": float(r["net_gain"])} for _, r in boosters.iterrows()],
        "value_after_profitable_upgrades": {k: (v.item() if hasattr(v, "item") else v) for k, v in improved.items()},
    }
