"""
Generate the project dataset (house_prices.csv).

Run:  python generate_dataset.py
The data is synthetic and reproducible (fixed random seed); see core/data.py for the formula.
"""
from core.config import DATA_FILE
from core.data import generate_dataset

if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv(DATA_FILE, index=False)
    print(f"Saved {DATA_FILE.name} with {len(df)} rows")
    print(df["segment"].value_counts().to_string())
