import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def bundle():
    from core.ml import load_bundle
    return load_bundle()


@pytest.fixture
def house():
    from core.config import DEFAULT_HOUSE
    return dict(DEFAULT_HOUSE)


@pytest.fixture
def villa(house):
    return dict(house, city="Bengaluru", property_type="Villa", area_sqft=3400, bedrooms=5, bathrooms=5,
                age_years=3, floor=1, distance_to_center_km=14.0, parking_spaces=3, furnishing="Furnished",
                near_metro="Yes")


@pytest.fixture
def starter(house):
    return dict(house, city="Pune", area_sqft=650, bedrooms=1, bathrooms=1, age_years=12, floor=3,
                distance_to_center_km=18.0, parking_spaces=0, furnishing="Unfurnished", gated_society="No")


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    import core.db as db
    monkeypatch.setattr(db, "DB_FILE", tmp_path / "test.db")
    db.init_db()
    return db
