"""SQLite storage for property records and their valuation history."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import pandas as pd

from .config import CATEGORICAL, DB_FILE, FEATURES, get_logger

log = get_logger(__name__)

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS properties (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    property_code TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    locality TEXT DEFAULT '',
    {", ".join(f"{f} {'TEXT' if f in CATEGORICAL else 'REAL'}" for f in FEATURES)},
    asking_price_lakh REAL,
    predicted_price REAL, price_low REAL, price_high REAL, price_per_sqft REAL,
    predicted_segment TEXT, segment_confidence REAL, deal_verdict TEXT,
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS valuation_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    property_code TEXT,
    predicted_price REAL, predicted_segment TEXT, asking_price_lakh REAL, deal_verdict TEXT,
    source TEXT, model_version INTEGER, created_at TEXT NOT NULL
);
"""

RESULT_COLS = ["predicted_price", "price_low", "price_high", "price_per_sqft", "predicted_segment",
               "segment_confidence"]


@contextmanager
def connect():
    DB_FILE.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_FILE)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db() -> None:
    with connect() as con:
        con.executescript(SCHEMA)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def next_code() -> str:
    with connect() as con:
        row = con.execute("SELECT MAX(id) AS m FROM properties").fetchone()
    return f"PROP-{1001 + (row['m'] or 0)}"


def _plain(v):
    v = v.item() if hasattr(v, "item") else v
    return None if isinstance(v, float) and np.isnan(v) else v


def upsert_property(code: str, title: str, features: dict, result: dict, locality: str = "",
                    asking_price: float | None = None, notes: str = "", source: str = "app",
                    model_version: int | None = None) -> None:
    """Insert a property or update the record with the same code, and log the valuation."""
    from .ml import deal_for  # local import to avoid a cycle

    values = {**{f: _plain(features[f]) for f in FEATURES}, **{c: _plain(result[c]) for c in RESULT_COLS}}
    asking = _plain(asking_price) if asking_price not in ("", None) else None
    asking = float(asking) if asking else None
    values["asking_price_lakh"] = asking
    values["deal_verdict"] = deal_for(asking, values["predicted_price"]) if asking else None
    now = _now()
    with connect() as con:
        exists = con.execute("SELECT 1 FROM properties WHERE property_code = ?", (code,)).fetchone()
        if exists:
            sets = ", ".join(f"{k} = ?" for k in values)
            con.execute(f"UPDATE properties SET title = ?, locality = ?, notes = ?, {sets}, updated_at = ? "
                        "WHERE property_code = ?", (title, locality, notes, *values.values(), now, code))
        else:
            cols = ", ".join(values)
            marks = ", ".join("?" for _ in values)
            con.execute(f"INSERT INTO properties (property_code, title, locality, notes, {cols}, created_at, updated_at) "
                        f"VALUES (?, ?, ?, ?, {marks}, ?, ?)", (code, title, locality, notes, *values.values(), now, now))
        con.execute("INSERT INTO valuation_log (property_code, predicted_price, predicted_segment, asking_price_lakh, "
                    "deal_verdict, source, model_version, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (code, values["predicted_price"], values["predicted_segment"], asking, values["deal_verdict"],
                     source, model_version, now))
    log.info("Saved property %s (%s)", code, source)


def list_properties() -> pd.DataFrame:
    with connect() as con:
        return pd.read_sql_query("SELECT * FROM properties ORDER BY updated_at DESC, id DESC", con)


def get_property(code: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM properties WHERE property_code = ?", (code,)).fetchone()
    return dict(row) if row else None


def delete_property(code: str) -> None:
    with connect() as con:
        con.execute("DELETE FROM properties WHERE property_code = ?", (code,))
    log.info("Deleted property %s", code)


def history(code: str | None = None, limit: int = 200) -> pd.DataFrame:
    q, args = "SELECT * FROM valuation_log", ()
    if code:
        q, args = q + " WHERE property_code = ?", (code,)
    with connect() as con:
        return pd.read_sql_query(q + " ORDER BY id DESC LIMIT ?", con, params=(*args, limit))


def count_properties() -> int:
    with connect() as con:
        return con.execute("SELECT COUNT(*) FROM properties").fetchone()[0]


LOCALITIES = {
    "Ahmedabad": ["Satellite", "Bopal", "Prahlad Nagar", "Gota"],
    "Pune": ["Baner", "Hinjewadi", "Kothrud", "Wakad"],
    "Hyderabad": ["Gachibowli", "Kondapur", "Madhapur", "Miyapur"],
    "Bengaluru": ["Whitefield", "Indiranagar", "HSR Layout", "Electronic City"],
    "Mumbai": ["Andheri", "Powai", "Thane", "Navi Mumbai"],
}
TYPE_SHORT = {"Apartment": "Apartment", "Independent House": "House", "Villa": "Villa"}


def demo_title(house: dict, locality: str) -> str:
    return f"{int(house['bedrooms'])} BHK {TYPE_SHORT[house['property_type']]}, {locality}"


def seed_demo(bundle: dict, df: pd.DataFrame, n: int = 30) -> int:
    """Fill an empty database with fictional demo listings so the dashboard is not empty."""
    init_db()
    if count_properties():
        return 0
    from .ml import predict  # local import to avoid a cycle
    sample = df.sample(n, random_state=7).reset_index(drop=True)
    preds = predict(bundle, sample)
    rng = np.random.default_rng(11)
    for i, row in sample.iterrows():
        house = row[FEATURES].to_dict()
        locality = LOCALITIES[house["city"]][i % 4]
        asking = round(float(preds.loc[i, "predicted_price"]) * float(rng.uniform(0.82, 1.22)), 1)
        upsert_property(f"PROP-{1001 + i}", demo_title(house, locality), house, preds.iloc[i].to_dict(),
                        locality=locality, asking_price=asking, source="demo",
                        model_version=bundle["meta"].get("version"))
    log.info("Seeded %s demo properties", n)
    return n
