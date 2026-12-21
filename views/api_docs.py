"""API: REST API status, documentation and a live tester."""
import json

import pandas as pd
import requests
import streamlit as st

from core.config import API_HOST, API_PORT, DEFAULT_HOUSE
from core.ui import api_status, callout, footer, page_header, section

BASE = f"http://{API_HOST}:{API_PORT}"
page_header("🔌", "REST API", "Use valuations in other systems (property portals, CRMs, mobile apps) over HTTP.")

status = api_status()
if status:
    callout(f"🟢 <b>API online</b> at <code>{BASE}</code> · model v{status.get('model_version')} · "
            f"interactive docs at <a href='{BASE}/docs' target='_blank'>{BASE}/docs</a>", "ok")
else:
    callout("⚪ <b>API offline.</b> START_APP.bat starts it automatically. To start it manually run "
            "<code>python -m uvicorn api:app --port 8000</code> in the project folder.", "info")
st.write("")

EXAMPLE = dict(DEFAULT_HOUSE, asking_price_lakh=95)
left, right = st.columns([1.1, 1], gap="large")
with left:
    with st.container(border=True):
        section("Endpoints", "📚")
        st.dataframe(pd.DataFrame([
            ("GET", "/health", "Service and model status"),
            ("GET", "/model", "Model card: version, metrics, features"),
            ("GET", "/schema", "Input fields with allowed ranges and options"),
            ("POST", "/predict", "Value one property (optional asking price → deal check)"),
            ("POST", "/predict/batch", "Value up to 1,000 properties"),
            ("POST", "/explain", "Valuation + per-feature price drivers + value boosters"),
        ], columns=["Method", "Path", "Description"]), hide_index=True, width="stretch")
    with st.container(border=True):
        section("Example request", "🧾")
        body = json.dumps(EXAMPLE, indent=2)
        t1, t2 = st.tabs(["Python", "PowerShell"])
        t1.code(f'import requests\n\nhouse = {body}\n\nr = requests.post("{BASE}/predict", json=house)\nprint(r.json())',
                language="python")
        t2.code(f"$body = '{json.dumps(EXAMPLE)}'\n"
                f"Invoke-RestMethod -Uri {BASE}/predict -Method Post -ContentType 'application/json' -Body $body",
                language="powershell")
with right:
    with st.container(border=True):
        section("Try it live", "⚡")
        payload = st.text_area("Request body (JSON)", json.dumps(EXAMPLE, indent=2), height=330)
        endpoint = st.segmented_control("Endpoint", ["/predict", "/explain"], default="/predict")
        if st.button("Send request", type="primary", icon=":material/send:", disabled=not status):
            try:
                r = requests.post(BASE + (endpoint or "/predict"), json=json.loads(payload), timeout=5)
                st.caption(f"HTTP {r.status_code} · {r.elapsed.total_seconds() * 1000:.0f} ms")
                st.json(r.json())
            except json.JSONDecodeError:
                st.error("The request body is not valid JSON.")
            except Exception as exc:
                st.error(f"Request failed: {exc}")
        if not status:
            st.caption("Start the API to enable live requests.")
footer()
