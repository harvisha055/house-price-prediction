"""About: project overview, architecture and technology stack."""
import streamlit as st

from core import APP_NAME, __version__
from core.ui import footer, get_bundle, get_data, page_header, section

bundle, df = get_bundle(), get_data()
meta = bundle["meta"]
page_header("ℹ️", f"About {APP_NAME}", "House Price Prediction System · AI / Machine Learning project")

a, b = st.columns([1.2, 1], gap="large")
with a:
    with st.container(border=True):
        section("The problem", "🎯")
        st.markdown("""
Buying or selling a home is one of the biggest financial decisions people make, yet most buyers cannot tell
whether an asking price is fair, and sellers often guess their price. **EstateIQ** estimates the **fair market
value** of a property from its size, rooms, age, location and amenities, explains the estimate, and shows
which upgrades are worth doing.

**What it does**
- Predicts the **fair price (₹ lakh)**, a **likely price range**, the **price per sq ft** and the **price segment**
- Explains **what drives the price**, showing the lakh each feature adds or removes
- **Deal check:** compares an asking price with the fair value (Good deal / Fair price / Overpriced)
- **Value boosters:** upgrades ranked by net gain (value added minus estimated cost)
- **What-if scenarios** before renovating or buying
- Manages **property records** with valuation history and downloadable **PDF reports**
- Values **many listings at once** from a CSV file
- Exposes everything through a documented **REST API**
""")
    with st.container(border=True):
        section("Machine-learning approach", "🧠")
        st.markdown(f"""
1. **Data:** {len(df):,} property sales × 12 features across 5 Indian cities (synthetic, reproducible, fixed seed).
2. **Preprocessing:** `StandardScaler` for numeric and `OneHotEncoder` for categorical features inside a
   scikit-learn `Pipeline`, so training and prediction always use identical transformations.
3. **Models compared:** Linear, Ridge, Random Forest and Gradient Boosting regressors; Logistic Regression,
   Random Forest and Gradient Boosting classifiers.
4. **Validation:** 80/20 hold-out split (stratified by segment) plus 5-fold cross-validation.
5. **Selected:** {meta['best_regressor']} (R² {meta['r2']:.3f}, CV R² {meta['cv_r2']:.3f}, MAE ₹{meta['mae']:.1f} L) and
   {meta['best_classifier']} (segment accuracy {meta['accuracy']:.1%}, ROC AUC {meta['roc_auc']:.3f}).
6. **Explainability:** exact additive contributions from the linear model. **Price range:** the 10th–90th
   percentile of the model's errors on unseen properties.
7. **Segments:** Budget < ₹1 Cr, Mid-range ₹1–1.75 Cr, Premium ≥ ₹1.75 Cr.
""")
with b:
    with st.container(border=True):
        section("Architecture", "🏗️")
        st.graphviz_chart("""
digraph G {
  rankdir=TB; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#99F6E4", fillcolor="#F0FDFA"];
  edge [color="#94A3B8"];
  data [label="house_prices.csv\\n(dataset)", fillcolor="#F1F5F9", color="#CBD5E1"];
  ml [label="core/ml.py\\ntraining · selection · explainability"];
  reg [label="models/\\nversioned model registry", fillcolor="#F1F5F9", color="#CBD5E1"];
  db [label="data/estateiq.db\\nSQLite property records", fillcolor="#F1F5F9", color="#CBD5E1"];
  ui [label="Streamlit web app\\n(app.py + views/)", fillcolor="#CCFBF1"];
  api [label="FastAPI REST API\\n(api.py)", fillcolor="#CCFBF1"];
  pdf [label="core/report.py\\nPDF valuation reports"];
  user [label="Buyers · Sellers · Agents", shape=ellipse, fillcolor="#ECFDF5", color="#A7F3D0"];
  ext [label="Other systems", shape=ellipse, fillcolor="#ECFDF5", color="#A7F3D0"];
  data -> ml -> reg; reg -> ui; reg -> api; ui -> db; ui -> pdf; user -> ui; ext -> api;
}""", width="stretch")
    with st.container(border=True):
        section("Technology stack", "🧰")
        st.markdown("""
| Layer | Technology |
|---|---|
| Language | Python 3 |
| Data | Pandas, NumPy |
| Machine learning | scikit-learn |
| Web app | Streamlit (multi-page) |
| Charts | Plotly |
| REST API | FastAPI + Uvicorn + Pydantic |
| Storage | SQLite |
| Reports | ReportLab (PDF) |
| Testing | pytest |
""")
    st.caption(f"Version {__version__} · model v{meta.get('version', 1)}. Valuations are estimates and do not "
               "replace a professional property valuation.")
footer()
