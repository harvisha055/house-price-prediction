"""Batch Upload: validate a listings CSV, value every property and save the results."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.config import FEATURES
from core.data import validate_houses
from core.db import next_code, upsert_property
from core.ml import deal_for, predict
from core.ui import (SEGMENT_COLORS, SEGMENT_ORDER, add_segment_lines, callout, chart, footer, get_bundle, get_data,
                     kpi_row, money, page_header, rupees, section)

bundle = get_bundle()
page_header("📂", "Batch upload", "Upload a list of properties as a CSV file and value all of them in seconds.")

sample = get_data().sample(20, random_state=3).reset_index(drop=True)
template = sample[FEATURES].copy()
template.insert(0, "title", [f"Sample listing {i + 1}" for i in range(len(template))])
rng = np.random.default_rng(5)
template["asking_price_lakh"] = (sample["price_lakh"] * rng.uniform(0.9, 1.15, len(sample))).round(1)

with st.container(border=True):
    a, b = st.columns([2, 1], gap="large")
    with a:
        upload = st.file_uploader("Listings CSV", type=["csv"], help="One row per property. Required columns: "
                                  + ", ".join(FEATURES) + ". Optional: title, property_code, asking_price_lakh.")
    with b:
        section("Need a file?", "📄")
        st.caption("Download the template, fill it in (Excel works), and upload it.")
        st.download_button("Download template CSV", template.to_csv(index=False).encode(), "listings_template.csv",
                           "text/csv", icon=":material/download:", width="stretch")
        use_demo = st.toggle("Use the 20-listing sample instead", value=upload is None)

raw = None
if upload is not None:
    try:
        raw = pd.read_csv(upload)
    except Exception as exc:
        st.error(f"Could not read the file: {exc}")
elif use_demo:
    raw = template

if raw is None:
    st.info("Upload a CSV or switch on the sample to see results.")
    st.stop()

clean, problems = validate_houses(raw)
if problems:
    with st.expander(f"⚠️ {len(problems)} data issue(s) found", expanded=clean.empty):
        for p in problems:
            st.markdown(f"- {p}")
if clean.empty:
    st.error("No valid rows to value.")
    st.stop()

preds = predict(bundle, clean)
out = pd.concat([clean, preds], axis=1)
if "title" not in out.columns:
    out.insert(0, "title", [f"Property {i + 1}" for i in range(len(out))])
if "asking_price_lakh" in out.columns:
    out["deal_verdict"] = [deal_for(a, p) if pd.notna(a) and a > 0 else None
                           for a, p in zip(out["asking_price_lakh"], out["predicted_price"])]

n = len(out)
deals = out["deal_verdict"] if "deal_verdict" in out.columns else pd.Series(dtype=object)
kpi_row([
    ("Properties", f"{n}", f"{len(raw) - n} skipped" if len(raw) > n else "all rows valid", "🏘️", "teal"),
    ("Total fair value", money(out["predicted_price"].sum()), f"median {money(out['predicted_price'].median())}",
     "💰", "teal"),
    ("Avg price / sq ft", rupees(out["price_per_sqft"].mean()), "across the upload", "📐", "blue"),
    ("Good deals", f"{int((deals == 'Good deal').sum())}", f"{int((deals == 'Overpriced').sum())} overpriced", "🏷️",
     "green"),
])
st.write("")

c1, c2 = st.columns([1, 1.6])
with c1:
    with st.container(border=True):
        counts = out["predicted_segment"].value_counts().reindex(SEGMENT_ORDER).fillna(0)
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.65, sort=False, textinfo="percent",
                               marker=dict(colors=[SEGMENT_COLORS[k] for k in counts.index],
                                           line=dict(color="white", width=3))))
        fig.update_layout(title="Price segments")
        chart(fig, 320)
with c2:
    with st.container(border=True):
        fig = px.histogram(out, x="predicted_price", color="predicted_segment", nbins=20,
                           color_discrete_map=SEGMENT_COLORS, category_orders={"predicted_segment": SEGMENT_ORDER},
                           labels={"predicted_price": "Fair value (₹ lakh)", "predicted_segment": "Segment"},
                           title="Fair value distribution")
        add_segment_lines(fig)
        fig.update_layout(bargap=.08)
        chart(fig, 320)

with st.container(border=True):
    section("Results", "📋")
    show = out.sort_values("predicted_price", ascending=False)
    lead = [c for c in ("title", "predicted_price", "price_low", "price_high", "asking_price_lakh", "deal_verdict",
                        "price_per_sqft", "predicted_segment") if c in show.columns]
    show = show[lead + [c for c in show.columns if c not in lead]]
    st.dataframe(show, hide_index=True, width="stretch", height=380, column_config={
        "predicted_price": st.column_config.NumberColumn("Fair (₹ L)", format="%.1f"),
        "price_low": st.column_config.NumberColumn("Low", format="%.0f"),
        "price_high": st.column_config.NumberColumn("High", format="%.0f"),
        "asking_price_lakh": st.column_config.NumberColumn("Asking (₹ L)", format="%.1f"),
        "price_per_sqft": st.column_config.NumberColumn("₹/sq ft", format="%.0f"),
        "segment_confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="percent"),
        "title": "Property", "predicted_segment": "Segment", "deal_verdict": "Deal"})
    s1, s2, s3 = st.columns([1, 1, 1.2])
    s1.download_button("Download results CSV", out.to_csv(index=False).encode(), "valuations.csv", "text/csv",
                       icon=":material/download:", type="primary", width="stretch")
    locality = s2.text_input("Locality / tag for saving", value="Batch", label_visibility="collapsed",
                             placeholder="Locality / tag")
    if s3.button(f"Save all {n} properties to records", icon=":material/save:", width="stretch"):
        start = int(next_code().split("-")[1])
        for i, r in out.reset_index(drop=True).iterrows():
            code = (str(r["property_code"]) if "property_code" in out.columns and pd.notna(r.get("property_code"))
                    else f"PROP-{start + i}")
            upsert_property(code, str(r["title"]), r[FEATURES].to_dict(), r[preds.columns].to_dict(),
                            locality=locality, asking_price=r.get("asking_price_lakh"), source="batch",
                            model_version=bundle["meta"].get("version"))
        st.toast(f"Saved {n} properties", icon="✅")
        callout(f"✅ Saved {n} properties to the records database.", "ok")
        st.page_link("views/properties.py", label="Open property records", icon=":material/arrow_forward:")
footer()
