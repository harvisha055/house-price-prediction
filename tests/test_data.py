import pandas as pd

from core.config import FEATURES
from core.data import generate_dataset, segment_for, validate_houses


def test_dataset_is_reproducible():
    assert generate_dataset().equals(generate_dataset())


def test_dataset_shape_and_targets():
    df = generate_dataset()
    assert len(df) == 1000
    assert set(FEATURES) <= set(df.columns)
    assert (df["price_lakh"] > 0).all()
    assert df["area_sqft"].between(400, 4000).all()
    assert (df["segment"] == df["price_lakh"].map(segment_for)).all()
    assert set(df["segment"]) == {"Budget", "Mid-range", "Premium"}


def test_validation_accepts_clean_rows():
    df = generate_dataset(20)
    clean, problems = validate_houses(df)
    assert len(clean) == 20 and problems == []


def test_validation_reports_missing_columns():
    clean, problems = validate_houses(pd.DataFrame({"area_sqft": [1000]}))
    assert clean.empty and "Missing required columns" in problems[0]


def test_validation_clips_and_skips_bad_rows():
    df = generate_dataset(5)
    df.loc[0, "area_sqft"] = 9999          # out of range -> clipped
    df.loc[1, "city"] = "Atlantis"         # invalid category -> skipped
    df.loc[2, "furnishing"] = "furnished"  # wrong case -> fixed
    clean, problems = validate_houses(df)
    assert len(clean) == 4
    assert clean["area_sqft"].max() == 4000
    assert "Furnished" in set(clean["furnishing"])
    assert any("skipped" in p for p in problems)
