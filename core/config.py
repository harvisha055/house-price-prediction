"""Central configuration: paths, feature schema, thresholds and logging."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "house_prices.csv"
MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "model.joblib"
MODEL_META = MODEL_DIR / "metadata.json"
DB_FILE = ROOT / "data" / "estateiq.db"
LOG_DIR = ROOT / "logs"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
CURRENCY = "₹"
UNIT = "Lakh"          # all prices are in Indian Rupees, lakh (1 lakh = 100,000)

API_HOST = "127.0.0.1"
API_PORT = 8000


@dataclass(frozen=True)
class NumericFeature:
    name: str
    label: str
    min: float
    max: float
    step: float
    default: float
    unit: str = ""
    help: str = ""


@dataclass(frozen=True)
class CategoricalFeature:
    name: str
    label: str
    options: tuple[str, ...]
    default: str
    help: str = ""


NUMERIC_FEATURES: tuple[NumericFeature, ...] = (
    NumericFeature("area_sqft", "Built-up area", 400, 4000, 10, 1200, "sq ft",
                   "Total built-up area of the property."),
    NumericFeature("bedrooms", "Bedrooms", 1, 6, 1, 2, "BHK", "Number of bedrooms."),
    NumericFeature("bathrooms", "Bathrooms", 1, 5, 1, 2, "", "Number of bathrooms."),
    NumericFeature("age_years", "Property age", 0, 40, 1, 8, "yrs", "Years since construction."),
    NumericFeature("floor", "Floor", 0, 30, 1, 4, "", "Floor number (0 = ground)."),
    NumericFeature("distance_to_center_km", "Distance to city centre", 1, 40, 0.5, 10, "km",
                   "Road distance to the city's central business district."),
    NumericFeature("parking_spaces", "Parking spaces", 0, 3, 1, 1, "", "Covered parking spaces included."),
)
CATEGORICAL_FEATURES: tuple[CategoricalFeature, ...] = (
    CategoricalFeature("city", "City", ("Ahmedabad", "Pune", "Hyderabad", "Bengaluru", "Mumbai"), "Ahmedabad",
                       "City where the property is located."),
    CategoricalFeature("property_type", "Property type", ("Apartment", "Independent House", "Villa"), "Apartment"),
    CategoricalFeature("furnishing", "Furnishing", ("Unfurnished", "Semi-Furnished", "Furnished"), "Semi-Furnished"),
    CategoricalFeature("gated_society", "Gated society", ("Yes", "No"), "Yes",
                       "Security, clubhouse and shared amenities."),
    CategoricalFeature("near_metro", "Near metro / transit", ("Yes", "No"), "No",
                       "Within 1 km of a metro or major transit station."),
)

NUMERIC = [f.name for f in NUMERIC_FEATURES]
CATEGORICAL = [f.name for f in CATEGORICAL_FEATURES]
FEATURES = NUMERIC + CATEGORICAL
FEATURE_SPEC = {f.name: f for f in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)}
LABELS = {f.name: f.label for f in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)}
DEFAULT_HOUSE = {f.name: f.default for f in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)}

# Features an owner can realistically change before selling (used for value boosters and scenarios)
ACTIONABLE = ["furnishing", "parking_spaces", "bathrooms"]

# Price segments (price in lakh >= threshold)
SEGMENTS = ("Budget", "Mid-range", "Premium")
SEGMENT_BANDS = (("Premium", 175), ("Mid-range", 100), ("Budget", 0))
# Deal verdict: asking price vs fair value (ratio - 1)
DEAL_BANDS = (("Overpriced", 0.10), ("Fair price", -0.10), ("Good deal", -1.0))


def get_logger(name: str = "estateiq") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        LOG_DIR.mkdir(exist_ok=True)
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        fh = logging.FileHandler(LOG_DIR / "estateiq.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
