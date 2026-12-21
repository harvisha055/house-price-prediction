"""
EstateIQ - House Price Prediction System
========================================
Main entry point of the Streamlit web application.

Run:   python -m streamlit run app.py      (or double-click START_APP.bat)
"""
import streamlit as st

from core import APP_NAME, __version__
from core.ui import api_status, get_bundle, inject_css

st.set_page_config(page_title=f"{APP_NAME} · House Price Prediction", page_icon="🏠",
                   layout="wide", initial_sidebar_state="expanded")
inject_css()
bundle = get_bundle()
meta = bundle["meta"]

pages = [
    st.Page("views/dashboard.py", title="Dashboard", icon=":material/space_dashboard:", default=True),
    st.Page("views/predict.py", title="Valuation", icon=":material/real_estate_agent:"),
    st.Page("views/scenarios.py", title="Scenario Studio", icon=":material/tune:"),
    st.Page("views/properties.py", title="Properties", icon=":material/home_work:"),
    st.Page("views/batch.py", title="Batch Upload", icon=":material/upload_file:"),
    st.Page("views/analytics.py", title="Market Analytics", icon=":material/insights:"),
    st.Page("views/model.py", title="Model", icon=":material/model_training:"),
    st.Page("views/api_docs.py", title="API", icon=":material/api:"),
    st.Page("views/about.py", title="About", icon=":material/info:"),
]
nav = st.navigation(pages, position="top")

with st.sidebar:
    st.markdown(f"### 🏠 {APP_NAME}")
    st.caption("House Price Prediction System")
    st.divider()
    st.markdown("**System status**")
    api = api_status()
    st.markdown(f'<div class="status"><span class="dot" style="background:#10B981"></span>'
                f'Model v{meta.get("version", 1)} · {meta["best_regressor"]}</div>'
                f'<div class="status"><span class="dot" style="background:#10B981"></span>'
                f'R² {meta["r2"]:.2f} · avg error ±₹{meta["mae"]:.1f} L</div>'
                f'<div class="status"><span class="dot" style="background:#10B981"></span>'
                f'Segment accuracy {meta["accuracy"]:.1%}</div>'
                f'<div class="status"><span class="dot" style="background:{"#10B981" if api else "#CBD5E1"}"></span>'
                f'REST API {"online" if api else "offline"}</div>', unsafe_allow_html=True)
    st.caption(f"Trained {meta['trained_at'][:16].replace('T', ' ')} UTC")
    st.divider()
    st.page_link("views/predict.py", label="Value a property", icon=":material/add_circle:")
    st.page_link("views/batch.py", label="Upload listings", icon=":material/upload:")
    st.page_link("views/properties.py", label="Saved properties", icon=":material/bookmark:")
    st.divider()
    st.caption(f"v{__version__} · for educational use")

nav.run()
