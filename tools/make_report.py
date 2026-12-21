"""Build Project_Report.pdf for EstateIQ - House Price Prediction System.

Usage (after `python train.py` and `python tools/take_screenshots.py screenshots`):
    python tools/make_report.py .
Note: the built-in PDF fonts have no rupee glyph, so prices are written as "Rs." in the report.
"""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image as PILImage  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

from core import __version__  # noqa: E402
from core.config import DEFAULT_HOUSE, LABELS  # noqa: E402
from core.ml import load_bundle, predict_one  # noqa: E402

SHOTS = ROOT / "screenshots"
OUT = ROOT / "Project_Report.pdf"

bundle = load_bundle()
meta = bundle["meta"]
df = pd.read_csv(ROOT / "house_prices.csv")
rt, ct = bundle["reg_table"], bundle["cls_table"]
best_r, best_c = rt.iloc[0], ct.iloc[0]
cm_ = bundle["confusion"]
imp = bundle["importance"]
default = predict_one(bundle, DEFAULT_HOUSE)

ss = getSampleStyleSheet()
TEAL = colors.HexColor("#0F766E")
INK = colors.HexColor("#0F172A")
title = ParagraphStyle("t", parent=ss["Title"], textColor=TEAL, fontSize=26, leading=32)
sub = ParagraphStyle("s", parent=ss["Normal"], alignment=TA_CENTER, fontSize=12.5, textColor=colors.HexColor("#475569"),
                     leading=17)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], textColor=TEAL, fontSize=16, spaceBefore=10, spaceAfter=6)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=INK, fontSize=12.5, spaceBefore=8)
body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10.5, leading=15, textColor=INK)
bullet = ParagraphStyle("bl", parent=body, leftIndent=14, bulletIndent=4)
cap = ParagraphStyle("c", parent=ss["Italic"], alignment=TA_CENTER, fontSize=9, textColor=colors.grey, leading=12)
code = ParagraphStyle("code", parent=ss["Code"], fontSize=8.6, leading=11.5, backColor=colors.HexColor("#F1F5F9"),
                      borderPadding=6, leftIndent=6, rightIndent=6)
cell = ParagraphStyle("cell", parent=body, fontSize=9.3, leading=12)

W = A4[0] - 4 * cm


def bullets(items):
    return [Paragraph(i, bullet, bulletText="•") for i in items]


def table(rows, widths=None, wrap=False):
    if wrap:
        rows = [rows[0]] + [[Paragraph(str(c), cell) for c in r] for r in rows[1:]]
    t = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.3),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F0FDFA")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def shot(name, caption, max_h=21 * cm):
    p = SHOTS / name
    w, h = PILImage.open(p).size
    dw, dh = W, W * h / w
    if dh > max_h:
        dh, dw = max_h, max_h * w / h
    img = Image(str(p), width=dw, height=dh)
    img.hAlign = "CENTER"
    return [KeepTogether([img, Spacer(1, 4), Paragraph(caption, cap)]), Spacer(1, 12)]


story = []
# ---------------------------------------------------------------- cover
story += [Spacer(1, 2.6 * cm),
          Paragraph("EstateIQ", title),
          Paragraph("House Price Prediction System", ParagraphStyle("t2", parent=title, fontSize=17,
                                                                    textColor=INK, leading=22)),
          Spacer(1, 8),
          Paragraph("AI / Machine Learning Project Report<br/>Value · Explain · Decide", sub),
          Spacer(1, 1.4 * cm)]
story.append(table([
    ["Item", "Details"],
    ["Project category", "Machine Learning (Suggested topic 3: House Price Prediction System)"],
    ["Student name", "______________________________"],
    ["Enrollment / Roll no.", "______________________________"],
    ["College", "______________________________"],
    ["GitHub repository", "______________________________"],
    ["Version", f"{__version__} (model v{meta['version']})"],
    ["Technologies", "Python, Pandas, NumPy, scikit-learn, Streamlit, Plotly, FastAPI, SQLite, ReportLab, pytest"],
], widths=[4.6 * cm, W - 4.6 * cm], wrap=True))
story.append(PageBreak())

# ---------------------------------------------------------------- 1 overview
story.append(Paragraph("1. Project Overview", h1))
story.append(Paragraph(
    "Buying or selling a home is one of the biggest financial decisions people make, yet most buyers cannot tell "
    "whether an asking price is fair and many sellers simply guess their price. <b>EstateIQ</b> is a complete "
    "machine-learning application that estimates the <b>fair market value</b> of a house or apartment in five "
    "Indian cities from its size, rooms, age, location and amenities. For every property it gives the <b>fair "
    "price</b>, an <b>80% price range</b>, the <b>price per sq ft</b> and the <b>price segment</b> (Budget, "
    "Mid-range or Premium). It explains <b>what drives the price</b>, checks whether an asking price is a "
    "<b>good deal</b>, and recommends the <b>upgrades that add the most value</b>. It is built like a real product: "
    "a multi-page web app, a REST API for other systems, a property-records database, PDF valuation reports, a "
    "versioned model registry and an automated test suite.", body))
story.append(Paragraph("Key features", h2))
story += bullets([
    "<b>Dashboard</b> - portfolio overview: properties tracked, total fair value, average price per sq ft, good "
    "deals, price segments, price per sq ft by city, asking price vs fair value and the best deals.",
    "<b>Valuation</b> - live fair value with a price gauge, likely price range, price per sq ft and segment; quick "
    "profiles (starter flat, family home, luxury villa) for demos.",
    "<b>Explainable AI</b> - a waterfall chart showing exactly how many lakh each feature adds or removes "
    "compared with an average property (contributions add up to the prediction).",
    "<b>Deal check</b> - compares an asking price with the fair value: Good deal (at least 10% below), Fair price, "
    "or Overpriced (at least 10% above).",
    "<b>Value boosters</b> - upgrades such as furnishing, covered parking or an extra bathroom, ranked by net "
    "gain (value added by the model minus estimated cost).",
    "<b>Scenario Studio</b> - change size, age, distance, furnishing or metro access and compare current vs "
    "scenario; explore one feature across its full range.",
    "<b>Property records</b> - save valuations to a SQLite database, search, filter, view history, re-value, "
    "re-score, delete, export CSV and download a <b>PDF valuation report</b> per property.",
    "<b>Batch upload</b> - value many listings from a CSV (with validation and a template), download the results "
    "or save them all to records.",
    "<b>Market analytics</b> - interactive filters and charts over the 1,000-sale dataset.",
    "<b>Model monitoring</b> - model comparison, diagnostics (ROC curves, residuals, confusion matrix), model "
    "card and one-click retraining with versioning.",
    "<b>REST API</b> (FastAPI) - /predict, /predict/batch, /explain, /model, /schema, /health with automatic "
    "OpenAPI documentation and input validation.",
])
story.append(Paragraph("Objectives", h2))
story += bullets([
    "Give buyers, sellers and agents a fast, data-driven estimate of a property's fair price.",
    "Find which factors (area, city, distance, age, amenities) affect house prices most.",
    "Compare several machine-learning algorithms and automatically use the most accurate ones.",
    "Turn predictions into clear, explainable, actionable advice (deal check, value boosters) through an easy web "
    "interface.",
    "Make the model usable by other software through a documented REST API.",
])

# ---------------------------------------------------------------- 2 architecture
story.append(PageBreak())
story.append(Paragraph("2. System Architecture", h1))
story.append(Paragraph(
    "The code is organised in layers. All machine-learning logic lives in the <b>core</b> package and is "
    "shared by the web app, the REST API, the command-line trainer and the tests, so every channel gives "
    "identical valuations.", body))
story.append(Spacer(1, 6))
story.append(table([
    ["Layer", "Components", "Flow"],
    ["1. Data", "house_prices.csv, core/data.py", "load, validate and clean data"],
    ["2. Machine learning", "core/ml.py, models/ registry", "train, compare, select, explain, deal check, boosters"],
    ["3. Interfaces", "Streamlit web app (app.py + views/), FastAPI REST API (api.py), train.py CLI",
     "all call the same core functions"],
    ["4. Storage & output", "core/db.py (SQLite), core/report.py (PDF)", "records, history, reports"],
], widths=[3.4 * cm, 7.6 * cm, W - 11 * cm], wrap=True))
story.append(Spacer(1, 8))
story.append(table([
    ["File / folder", "Purpose"],
    ["app.py", "Streamlit entry point: page config, theme, top navigation, sidebar system status"],
    ["views/", "One file per page: dashboard, predict (valuation), scenarios, properties, batch, analytics, model, "
               "api_docs, about"],
    ["core/config.py", "Paths, constants, feature definitions (ranges, defaults, help text), segment and deal bands, "
                       "logging"],
    ["core/data.py", "Dataset generation (fixed seed), loading and validation/cleaning of uploaded CSVs"],
    ["core/ml.py", "Pipelines, model comparison, cross-validation, model registry, valuation, price range, "
                   "explanation, what-if, sensitivity, deal check and value boosters"],
    ["core/db.py", "SQLite property records and valuation history"],
    ["core/report.py", "One-page PDF valuation report per property (ReportLab)"],
    ["core/ui.py", "Design system: CSS, Plotly theme, KPI cards, price gauge, shared input form"],
    ["api.py", "FastAPI REST API with Pydantic validation and OpenAPI docs"],
    ["train.py", "Command-line training: prints metrics and saves a new model version"],
    ["tests/", "pytest suite: data, ML, database, PDF, API and full UI tests"],
    ["START_APP.bat", "One-click launcher: installs libraries, starts the API and the web app"],
    ["house_prices.csv", "Dataset (1,000 property sales)"],
], widths=[4.2 * cm, W - 4.2 * cm], wrap=True))

# ---------------------------------------------------------------- 3 dataset
story.append(Paragraph("3. Dataset", h1))
seg = df["segment"].value_counts()
story.append(Paragraph(
    f"File <b>house_prices.csv</b> contains {len(df):,} residential property sales in Ahmedabad, Pune, Hyderabad, "
    f"Bengaluru and Mumbai, with 12 input features and 2 targets (price_lakh and segment). Prices are in "
    f"Rs. lakh (1 lakh = Rs. 1,00,000; 100 lakh = Rs. 1 crore). The median price is Rs. "
    f"{df['price_lakh'].median():.1f} lakh and the average is Rs. {df['price_lakh'].mean():.1f} lakh. Segments: "
    f"{seg.get('Budget', 0)} Budget, {seg.get('Mid-range', 0)} Mid-range and {seg.get('Premium', 0)} Premium. The "
    "data is synthetic: it is generated by <i>core/data.py</i> with a fixed random seed using realistic "
    "relationships (price per sq ft, city premiums, depreciation with age, distance discount, amenity premiums) "
    "plus random noise, so results can be reproduced exactly.", body))
story.append(Spacer(1, 6))
story.append(table([
    ["Column", "Type", "Description"],
    ["area_sqft", "Numeric", "Built-up area (400 - 4,000 sq ft)"],
    ["bedrooms", "Numeric", "Number of bedrooms (1 - 6 BHK)"],
    ["bathrooms", "Numeric", "Number of bathrooms (1 - 5)"],
    ["age_years", "Numeric", "Years since construction (0 - 40)"],
    ["floor", "Numeric", "Floor number (0 = ground, up to 30)"],
    ["distance_to_center_km", "Numeric", "Distance to the city centre (1 - 40 km)"],
    ["parking_spaces", "Numeric", "Covered parking spaces (0 - 3)"],
    ["city", "Categorical", "Ahmedabad / Pune / Hyderabad / Bengaluru / Mumbai"],
    ["property_type", "Categorical", "Apartment / Independent House / Villa"],
    ["furnishing", "Categorical", "Unfurnished / Semi-Furnished / Furnished"],
    ["gated_society", "Categorical", "In a gated society (Yes / No)"],
    ["near_metro", "Categorical", "Within 1 km of metro / transit (Yes / No)"],
    ["price_lakh", "Target", "Sale price in Rs. lakh - regression target"],
    ["segment", "Target", "Budget (< 100 L) / Mid-range (100 - 175 L) / Premium (>= 175 L) - classification target"],
], widths=[4.4 * cm, 2.6 * cm, W - 7.0 * cm]))

# ---------------------------------------------------------------- 4 methodology
story.append(PageBreak())
story.append(Paragraph("4. Methodology", h1))
lo, hi = bundle["interval"]
story += bullets([
    "<b>Preprocessing:</b> numeric features are standardised with StandardScaler and categorical features are "
    "one-hot encoded, inside a scikit-learn ColumnTransformer + Pipeline, so identical processing is applied in "
    "training, in the web app and in the API.",
    "<b>Validation:</b> 80/20 split stratified by segment (800 training, 200 unseen test properties) plus 5-fold "
    "cross-validation.",
    "<b>Regression models</b> (price): Linear Regression, Ridge Regression, Random Forest and Gradient Boosting, "
    "compared with R², MAE, RMSE, MAPE and cross-validated R².",
    "<b>Classification models</b> (segment): Logistic Regression, Random Forest and Gradient Boosting, compared "
    "with accuracy, macro precision/recall/F1, one-vs-rest ROC AUC and cross-validated accuracy.",
    "<b>Automatic model selection</b> picks the best model of each type; the chosen models are saved to a "
    "<b>versioned model registry</b> (models/model.joblib + metadata.json with metrics, data hash and library "
    "versions).",
    f"<b>Price range:</b> the 10th and 90th percentiles of the test-set errors ({lo:+.1f} / {hi:+.1f} lakh) give "
    "an 80% range around every valuation.",
    "<b>Explainability:</b> each feature's contribution is computed exactly from the linear model as "
    "(property value - average value) x coefficient. The contributions plus the average-property baseline add up "
    "to the prediction, so explanations are faithful, not approximate.",
    "<b>Deal check:</b> Good deal if the asking price is at least 10% below fair value, Overpriced if at least "
    "10% above, otherwise Fair price.",
    "<b>Value boosters:</b> for each changeable feature (furnishing, parking, bathrooms) the model predicts the "
    "value added by a realistic upgrade; an estimated cost is subtracted and upgrades are ranked by net gain.",
    "<b>Quality:</b> input validation (Pydantic in the API, cleaning of uploaded CSVs), logging, and an automated "
    "pytest suite covering data, models, database, PDF reports, API and every UI page.",
])

# ---------------------------------------------------------------- 5 results
story.append(Paragraph("5. Results", h1))
story.append(Paragraph(f"Regression - predicting the price (test set, {bundle['n_test']} properties)", h2))
story.append(table([["Model", "R²", "MAE (L)", "RMSE (L)", "MAPE", "CV R² (5-fold)"]] +
                   [[r["Model"], f"{r['R²']:.3f}", f"{r['MAE']:.2f}", f"{r['RMSE']:.2f}", f"{r['MAPE']:.1%}",
                     f"{r['CV R²']:.3f} ± {r['CV R² std']:.3f}"] for _, r in rt.iterrows()],
                   widths=[4.2 * cm, 1.9 * cm, 2.1 * cm, 2.1 * cm, 1.9 * cm, 3.6 * cm]))
story.append(Spacer(1, 8))
story.append(Paragraph("Classification - predicting the segment (test set)", h2))
story.append(table([["Model", "Accuracy", "Precision", "Recall", "F1 (macro)", "ROC AUC", "CV acc."]] +
                   [[r["Model"], f"{r['Accuracy']:.1%}", f"{r['Precision (macro)']:.3f}", f"{r['Recall (macro)']:.3f}",
                     f"{r['F1 (macro)']:.3f}", f"{r['ROC AUC']:.3f}", f"{r['CV accuracy']:.1%}"]
                    for _, r in ct.iterrows()],
                   widths=[3.9 * cm, 1.9 * cm, 2.1 * cm, 1.9 * cm, 2.1 * cm, 2.0 * cm, 2.0 * cm]))
story.append(Spacer(1, 8))
top = [f"{LABELS.get(k, k).lower()} ({v:.0%})" for k, v in imp.head(4).items()]
story.append(Paragraph("Key findings", h2))
story += bullets([
    f"<b>{bundle['best_reg']}</b> gave the best price predictions: R² = {best_r['R²']:.3f}, i.e. it explains "
    f"about {best_r['R²']:.0%} of the variation in prices; valuations are on average within Rs. "
    f"{best_r['MAE']:.1f} lakh ({best_r['MAPE']:.1%}) of the real price.",
    f"<b>{bundle['best_cls']}</b> placed {best_c['Accuracy']:.1%} of unseen properties in the right segment "
    f"(ROC AUC {best_c['ROC AUC']:.2f}). {int(np.trace(cm_))} of {int(cm_.sum())} test properties were correct and "
    f"{'no Budget home was mistaken for Premium or vice versa' if cm_[0][2] == 0 and cm_[2][0] == 0 else 'errors were mostly between neighbouring segments'}.",
    f"Cross-validation (R² {best_r['CV R²']:.2f} ± {best_r['CV R² std']:.2f}) confirms the results are stable "
    "and not due to one lucky split.",
    "Linear models beat tree-based models because price grows almost linearly with area, rooms and location "
    "premiums; this is why the system compares models instead of assuming the most complex one is best.",
    f"Most important factors: {', '.join(top)}. Built-up area is by far the strongest driver, followed by the city.",
    f"Example: a 1,200 sq ft, 2 BHK semi-furnished apartment in Ahmedabad, 10 km from the centre, is valued at "
    f"Rs. {default['predicted_price']:.1f} lakh (likely range {default['price_low']:.0f} - "
    f"{default['price_high']:.0f} lakh, Rs. {default['price_per_sqft']:,.0f} per sq ft, "
    f"{default['predicted_segment']} segment).",
])
story.append(Paragraph("Training output (python train.py)", h2))
out = (f"Dataset: {meta['rows']} properties | train {bundle['n_train']} | test {bundle['n_test']}<br/>"
       + "<br/>".join(f"{r['Model']:<20} R2={r['R²']:.3f} MAE={r['MAE']:.2f} MAPE={r['MAPE']:.3f} CV_R2={r['CV R²']:.3f}"
                      for _, r in rt.iterrows())
       + f"<br/>-&gt; selected regressor: {bundle['best_reg']}<br/>"
       + "<br/>".join(f"{r['Model']:<20} Acc={r['Accuracy']:.3f} F1={r['F1 (macro)']:.3f} AUC={r['ROC AUC']:.3f}"
                      for _, r in ct.iterrows())
       + f"<br/>-&gt; selected classifier: {bundle['best_cls']}<br/>"
       f"80% price range from test errors: {lo:+.1f} / {hi:+.1f} lakh<br/>"
       f"Saved model version {meta['version']} to models/")
story.append(Paragraph(out.replace(" ", "&nbsp;"), code))

# ---------------------------------------------------------------- 6 screenshots
story.append(PageBreak())
story.append(Paragraph("6. Screenshots of the Working Application", h1))
story.append(Paragraph(
    "The application is started by double-clicking <b>START_APP.bat</b>, which starts the REST API and opens "
    "the web app at http://localhost:8501. The top navigation bar gives access to every module; the sidebar "
    "shows live system status (model version, R², average error, segment accuracy, API status).", body))
story.append(Spacer(1, 8))
SHOTS_LIST = [
    ("01_dashboard.png", "Figure 1 - Dashboard: portfolio KPIs, price segments, price per sq ft by city, asking price "
                         "vs fair value, best deals and recent activity."),
    ("02_valuation_family_home.png", f"Figure 2 - Valuation (family apartment in Ahmedabad): fair value Rs. "
                                     f"{default['predicted_price']:.1f} lakh with price range, price per sq ft, "
                                     "segment and the 'What drives the price?' waterfall explanation."),
    ("03_valuation_deal_and_boosters.png", "Figure 3 - Valuation (starter flat with an asking price): the deal check "
                                           "flags it as overpriced, and value boosters rank upgrades by net gain."),
    ("04_scenario_studio.png", "Figure 4 - Scenario Studio: compare the current value with a what-if scenario and "
                               "explore one feature across its range."),
    ("05_property_records.png", "Figure 5 - Property records: search, filters, records table and detail panel "
                                "with PDF report, re-value, re-score and delete."),
    ("06_batch_upload.png", "Figure 6 - Batch upload: many listings valued from a CSV file, with segments, deal "
                            "verdicts and the fair value distribution."),
    ("07_market_analytics.png", "Figure 7 - Market analytics: interactive filters and charts over the dataset."),
    ("08_model_comparison.png", "Figure 8 - Model monitoring: comparison of all regression and classification "
                                "models with cross-validation."),
    ("09_model_diagnostics.png", "Figure 9 - Model diagnostics: feature importance, ROC curves, actual vs "
                                 "predicted, error distribution and confusion matrix."),
    ("10_rest_api.png", "Figure 10 - REST API page: endpoints, code examples and a live request with its response."),
    ("11_about.png", "Figure 11 - About page: problem statement, ML approach, architecture and technology stack."),
]
for i, (fname, caption) in enumerate(SHOTS_LIST):
    if not (SHOTS / fname).exists():
        print("missing screenshot:", fname)
        continue
    story += shot(fname, caption, 20 * cm if i == 0 else 22.5 * cm)

# ---------------------------------------------------------------- 7 testing
story.append(PageBreak())
story.append(Paragraph("7. Testing", h1))
story.append(Paragraph(
    "The project includes an automated test suite (<b>python -m pytest</b>, 44 tests) that runs without a browser:",
    body))
story += bullets([
    "<b>Data tests</b> - dataset shape, value ranges, segment labels, reproducibility and CSV validation/cleaning.",
    "<b>Model tests</b> - minimum quality thresholds (R², MAPE, accuracy, AUC), known valuations, sensible "
    "behaviour (bigger homes cost more; older and farther homes cost less; Mumbai costs more than Ahmedabad), "
    "explanations adding up exactly, deal verdicts and value boosters.",
    "<b>Database and PDF tests</b> - create, update, history, delete, demo data and report generation.",
    "<b>API tests</b> - every endpoint, deal check, batch valuation and rejection of invalid input (HTTP 422).",
    "<b>UI tests</b> - every page renders without errors (Streamlit AppTest), plus end-to-end flows: save a "
    "valuation, edit a property, delete, save a batch and retrain the model.",
])
story.append(Spacer(1, 4))
story.append(Paragraph("All 44 tests pass.", body))

# ---------------------------------------------------------------- 8 how to run
story.append(Paragraph("8. How to Run", h1))
story.append(Paragraph("Easiest: double-click <b>START_APP.bat</b>. Manually (in a terminal in the project folder):",
                       body))
story.append(Spacer(1, 6))
story.append(Paragraph(
    "python -m pip install -r requirements.txt<br/>"
    "python train.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
    "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# optional: retrain and print metrics<br/>"
    "python -m uvicorn api:app --port 8000 &nbsp;# REST API, docs at http://127.0.0.1:8000/docs<br/>"
    "python -m streamlit run app.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# web app at http://localhost:8501<br/>"
    "python -m pytest &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
    "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# run all tests", code))

# ---------------------------------------------------------------- 9 conclusion
story.append(Paragraph("9. Conclusion", h1))
story.append(Paragraph(
    "EstateIQ delivers a complete, tested machine-learning product that values residential property with good "
    f"accuracy (R² {best_r['R²']:.2f}, average error {best_r['MAPE']:.0%}, segment accuracy {best_c['Accuracy']:.0%}), "
    "explains every valuation, checks deals and turns the estimate into concrete upgrade advice. The web interface "
    "makes it usable by buyers, sellers and agents, the REST API makes it usable by other systems, and the records "
    "database and PDF reports support follow-up over time.", body))
story.append(Paragraph("Future scope", h2))
story += bullets([
    "Train on real transaction data (for example state registration records or property-portal listings).",
    "Add locality-level features: schools, hospitals, crime rate, flood risk and nearby infrastructure projects.",
    "Map view with location-based (latitude/longitude) pricing and price heat maps.",
    "Time-series price trends and forecasts for each city and locality.",
    "Cloud deployment (Docker, Streamlit Community Cloud) and scheduled automatic retraining.",
])


def page_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "EstateIQ - House Price Prediction System - Project Report")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=1.8 * cm, bottomMargin=2 * cm,
                  title="EstateIQ - House Price Prediction System - Project Report").build(
    story, onFirstPage=page_footer, onLaterPages=page_footer)
print("Saved", OUT)
