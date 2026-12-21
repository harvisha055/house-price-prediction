"""Dataset generation, loading and validation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (CATEGORICAL_FEATURES, DATA_FILE, FEATURES, NUMERIC_FEATURES, RANDOM_STATE,
                     SEGMENT_BANDS, get_logger)

log = get_logger(__name__)

CITY_PREMIUM = {"Ahmedabad": 0, "Pune": 18, "Hyderabad": 22, "Bengaluru": 35, "Mumbai": 70}
TYPE_PREMIUM = {"Apartment": 0, "Independent House": 18, "Villa": 45}
FURNISH_PREMIUM = {"Unfurnished": 0, "Semi-Furnished": 6, "Furnished": 14}


def segment_for(price: float) -> str:
    return next(s for s, cut in SEGMENT_BANDS if price >= cut)


def generate_dataset(n: int = 1000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create a reproducible synthetic dataset of residential property sales in Indian cities.

    The price (in ₹ lakh) depends on size, rooms, age, location, property type and amenities,
    plus random noise. The fixed seed makes the file identical on every run.
    """
    rng = np.random.default_rng(seed)
    city = rng.choice(list(CITY_PREMIUM), n, p=[0.22, 0.22, 0.2, 0.2, 0.16])
    ptype = rng.choice(list(TYPE_PREMIUM), n, p=[0.65, 0.25, 0.10])
    mean_area = pd.Series(ptype).map({"Apartment": 1100, "Independent House": 1800, "Villa": 2800}).to_numpy()
    sd_area = pd.Series(ptype).map({"Apartment": 330, "Independent House": 450, "Villa": 550}).to_numpy()
    area = (np.clip(rng.normal(mean_area, sd_area), 400, 4000) / 10).round() * 10
    bedrooms = np.clip(np.round(area / 520 + rng.normal(0, 0.45, n)), 1, 6).astype(int)
    bathrooms = np.clip(bedrooms + rng.choice([-1, 0, 0, 1], n), 1, 5).astype(int)
    age = np.clip(rng.gamma(2.0, 5.0, n), 0, 40).round().astype(int)
    floor = np.where(ptype == "Apartment", np.clip(rng.gamma(1.6, 3.5, n), 0, 30).round(),
                     rng.integers(0, 3, n)).astype(int)
    distance = np.clip(1 + rng.gamma(2.4, 4.5, n), 1, 40).round(1)
    parking = np.where(ptype == "Villa", rng.integers(2, 4, n),
                       rng.choice([0, 1, 1, 2], n)).astype(int)
    furnishing = rng.choice(list(FURNISH_PREMIUM), n, p=[0.35, 0.45, 0.20])
    gated = np.where(ptype == "Apartment", rng.choice(["Yes", "No"], n, p=[0.7, 0.3]),
                     rng.choice(["Yes", "No"], n, p=[0.45, 0.55]))
    metro = rng.choice(["Yes", "No"], n, p=[0.3, 0.7])

    price = (
        5
        + 0.05 * area
        + 4 * bedrooms
        + 6 * bathrooms
        - 0.9 * age
        + 0.4 * floor
        - 1.3 * distance
        + 5 * parking
        + pd.Series(city).map(CITY_PREMIUM).to_numpy()
        + pd.Series(ptype).map(TYPE_PREMIUM).to_numpy()
        + pd.Series(furnishing).map(FURNISH_PREMIUM).to_numpy()
        + np.where(gated == "Yes", 9, 0)
        + np.where(metro == "Yes", 12, 0)
        + rng.normal(0, 17, n)
    )
    price = np.clip(price, 12, None).round(1)
    return pd.DataFrame({
        "city": city, "property_type": ptype, "area_sqft": area.astype(int), "bedrooms": bedrooms,
        "bathrooms": bathrooms, "age_years": age, "floor": floor, "distance_to_center_km": distance,
        "parking_spaces": parking, "furnishing": furnishing, "gated_society": gated, "near_metro": metro,
        "price_lakh": price, "segment": [segment_for(p) for p in price],
    })


def load_dataset() -> pd.DataFrame:
    """Load the dataset, generating it first if the CSV does not exist."""
    if not DATA_FILE.exists():
        log.info("Dataset not found, generating %s", DATA_FILE.name)
        generate_dataset().to_csv(DATA_FILE, index=False)
    return pd.read_csv(DATA_FILE)


def validate_houses(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Check uploaded property rows against the feature schema.

    Returns the cleaned frame (only valid rows, numeric values clipped to the allowed range)
    and a list of human-readable problems.
    """
    problems: list[str] = []
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return df.iloc[0:0], [f"Missing required columns: {', '.join(missing)}"]

    clean = df.copy()
    bad_rows = pd.Series(False, index=clean.index)
    for f in NUMERIC_FEATURES:
        values = pd.to_numeric(clean[f.name], errors="coerce")
        nan = values.isna()
        if nan.any():
            problems.append(f"{int(nan.sum())} row(s) have a non-numeric '{f.name}'")
            bad_rows |= nan
        out = (values < f.min) | (values > f.max)
        if out.any():
            problems.append(f"{int(out.sum())} row(s) had '{f.name}' outside {f.min:g}-{f.max:g}; values were clipped")
        clean[f.name] = values.clip(f.min, f.max)
    for f in CATEGORICAL_FEATURES:
        values = clean[f.name].astype(str).str.strip()
        lookup = {o.lower(): o for o in f.options}
        mapped = values.str.lower().map(lookup)
        invalid = mapped.isna()
        if invalid.any():
            problems.append(f"{int(invalid.sum())} row(s) have an invalid '{f.name}' (allowed: {', '.join(f.options)})")
            bad_rows |= invalid
        clean[f.name] = mapped
    if "asking_price_lakh" in clean.columns:
        clean["asking_price_lakh"] = pd.to_numeric(clean["asking_price_lakh"], errors="coerce")
    if bad_rows.any():
        problems.append(f"{int(bad_rows.sum())} invalid row(s) were skipped")
    return clean.loc[~bad_rows].reset_index(drop=True), problems
