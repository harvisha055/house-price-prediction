# 🏠 EstateIQ — House Price Prediction System

**Value · Explain · Decide.** EstateIQ is an end-to-end machine-learning application that estimates the **fair
market value** of a house or apartment in five Indian cities, gives a **likely price range**, the **price per sq ft**
and the **price segment**, explains **what drives the price**, checks whether an asking price is a **good deal**, and
recommends the **upgrades that add the most value**.

> AI / Machine Learning project · Suggested topic 3 (ML: House Price Prediction System)

![Dashboard](screenshots/01_dashboard.png)

---

## ✨ Features

| Module | What it does |
|---|---|
| **Dashboard** | Portfolio KPIs, price segments, price per sq ft by city, asking vs fair value, best deals, recent activity |
| **Valuation** | Live fair value with a price gauge, 80 % price range, price per sq ft, segment and quick demo profiles |
| **Explainable AI** | A waterfall chart of the lakh each feature adds or removes. The contributions add up exactly to the prediction |
| **Deal check** | Compares an asking price with the fair value: Good deal (≥ 10 % below), Fair price, Overpriced (≥ 10 % above) |
| **Value boosters** | Upgrades (furnishing, parking, bathroom) ranked by net gain = value added − estimated cost |
| **Scenario Studio** | Change size, age, location or amenities and compare current vs scenario. Explore one feature across its range |
| **Property records** | SQLite database with search and filters, valuation history, re-value, re-score, delete, CSV export and a **PDF valuation report** |
| **Batch upload** | Value many listings from a CSV, with validation and a template. Download the results or save them all |
| **Market analytics** | Interactive filters and charts over the 1,000-sale dataset |
| **Model monitoring** | Model comparison, ROC curves, residuals, confusion matrix, a model card and **one-click retraining** with versioning |
| **REST API** | FastAPI endpoints `/predict`, `/predict/batch`, `/explain`, `/model`, `/schema` and `/health`, with OpenAPI docs |

## 📊 Results (unseen test set, 200 properties)

| Task | Selected model | Score |
|---|---|---|
| Price (regression) | Linear Regression | **R² 0.943**, MAE ₹13.3 lakh (11.6 % MAPE), 5-fold CV R² 0.932 ± 0.008 |
| Segment (3-class classification) | Logistic Regression | **Accuracy 85.0 %**, ROC AUC 0.954 (one-vs-rest), 5-fold CV accuracy 84.4 % |

Four regressors (Linear, Ridge, Random Forest, Gradient Boosting) and three classifiers (Logistic Regression,
Random Forest, Gradient Boosting) are compared. The best model of each type is selected automatically.

## 🚀 Quick start (Windows)

Double-click **`START_APP.bat`**. It installs the libraries, starts the REST API and opens the web app at
<http://localhost:8501>.

To start it manually, open a terminal in the project folder (Python 3.10+):

```powershell
python -m pip install -r requirements.txt
python -m uvicorn api:app --port 8000          # REST API  → http://127.0.0.1:8000/docs
python -m streamlit run app.py                 # Web app   → http://localhost:8501
```

The web app also works without the API; the sidebar then shows "API offline".

Optional commands:

```powershell
python train.py               # retrain, print the metrics and save a new model version
python generate_dataset.py    # re-create house_prices.csv (fixed seed, same data)
python -m pytest              # run the full test suite (44 tests)
```

## 🏗️ Architecture

```
house_prices.csv ──► core/data.py (load · validate)
                            │
     core/ml.py (train · compare · select · explain · deal check · value boosters) ──► models/ (versioned registry)
                            │
        ┌───────────────────┼────────────────────┐
 Streamlit web app     FastAPI REST API       train.py CLI
 (app.py + views/)       (api.py)             (retraining)
        │
 core/db.py (SQLite records) · core/report.py (PDF valuation reports)
```

```
├── app.py                 Streamlit entry point (navigation, theme, sidebar status)
├── views/                 One file per page (dashboard, predict, scenarios, properties, batch, analytics, model, api_docs, about)
├── core/
│   ├── config.py          Paths, constants, feature definitions, segment & deal bands, logging
│   ├── data.py            Dataset generation, loading and CSV validation
│   ├── ml.py              Pipelines, model comparison, registry, valuation, explanations, value boosters
│   ├── db.py              SQLite property records & valuation history
│   ├── report.py          Per-property PDF valuation report (ReportLab)
│   └── ui.py              Design system: CSS, Plotly theme, KPI cards, price gauge, input form
├── api.py                 FastAPI REST API
├── train.py               Command-line training
├── tests/                 pytest suite (data, ML, DB, PDF, API, every UI page, end-to-end flows)
├── tools/                 Screenshot capture and report builder
├── house_prices.csv       Dataset
├── requirements.txt
├── START_APP.bat
└── Project_Report.pdf
```

## 🧠 Machine-learning approach

1. **Data:** 1,000 property sales with 12 features: built-up area, bedrooms, bathrooms, age, floor, distance to
   the city centre, parking, city (Ahmedabad, Pune, Hyderabad, Bengaluru, Mumbai), property type, furnishing,
   gated society and metro access. Prices are in ₹ lakh (1 lakh = ₹1,00,000; 100 lakh = ₹1 crore). The data is
   synthetic and reproducible (fixed seed).
2. **Preprocessing:** `StandardScaler` for numeric features and `OneHotEncoder` for categorical features, inside a
   `ColumnTransformer` + `Pipeline`.
3. **Validation:** 80/20 split stratified by segment plus 5-fold cross-validation.
4. **Price range:** the 10th and 90th percentiles of the model's errors on unseen properties give an 80 % range.
5. **Explainability:** each feature's contribution is `(value − average) × coefficient` from the linear model, plus a
   baseline. This is exact, not an approximation.
6. **Segments:** Budget < ₹1 Cr, Mid-range ₹1–1.75 Cr, Premium ≥ ₹1.75 Cr.

## 🔌 REST API example

```python
import requests
house = {"area_sqft": 1200, "bedrooms": 2, "bathrooms": 2, "age_years": 8, "floor": 4,
         "distance_to_center_km": 10, "parking_spaces": 1, "city": "Ahmedabad", "property_type": "Apartment",
         "furnishing": "Semi-Furnished", "gated_society": "Yes", "near_metro": "No", "asking_price_lakh": 95}
print(requests.post("http://127.0.0.1:8000/predict", json=house).json())
# {'predicted_price': 87.9, 'price_low': 68.0, 'price_high': 109.9, 'price_per_sqft': 7328.0,
#  'predicted_segment': 'Budget', 'segment_confidence': 0.7529, 'deal_verdict': 'Fair price'}
```

## 🧪 Testing

```powershell
python -m pytest
```

The tests cover:

- dataset reproducibility and validation;
- model-quality thresholds, known valuations and sensible behaviour (bigger = pricier, older/farther = cheaper);
- explanations adding up exactly;
- deal verdicts and value boosters;
- database and PDF generation;
- every API endpoint, including rejection of invalid input;
- every UI page rendering without errors;
- end-to-end flows: save, edit, delete, batch save and retrain.

## 🛠️ Tech stack

Python · Pandas · NumPy · scikit-learn · Streamlit · Plotly · FastAPI · Uvicorn · Pydantic · SQLite · ReportLab · pytest

---

*Educational project. Valuations are estimates and do not replace a professional property valuation.*
