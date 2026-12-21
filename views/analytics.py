"""Market Analytics: interactive exploration of the training dataset."""
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.config import CATEGORICAL, FEATURE_SPEC, LABELS, NUMERIC
from core.ui import (SEGMENT_COLORS, SEGMENT_ORDER, TEAL, add_segment_lines, chart, footer, get_data, kpi_row, money,
                     page_header, rupees, section)

df = get_data().assign(price_per_sqft=lambda d: d["price_lakh"] * 100000 / d["area_sqft"])
page_header("📊", "Market analytics", f"Explore {len(df):,} property sales across 5 cities. Filters apply to every chart.")

with st.container(border=True):
    section("Filters", "🔎")
    a, b, c, d = st.columns(4)
    city = a.multiselect("City", list(FEATURE_SPEC["city"].options), placeholder="All")
    ptype = b.multiselect("Property type", list(FEATURE_SPEC["property_type"].options), placeholder="All")
    beds = c.multiselect("Bedrooms (BHK)", sorted(df["bedrooms"].unique()), placeholder="All")
    area = d.slider("Area (sq ft)", 400, 4000, (400, 4000), 50)

view = df[df["area_sqft"].between(*area)]
for col, sel in [("city", city), ("property_type", ptype), ("bedrooms", beds)]:
    if sel:
        view = view[view[col].isin(sel)]
if view.empty:
    st.warning("No properties match these filters.")
    st.stop()

kpi_row([
    ("Properties", f"{len(view):,}", f"{len(view) / len(df):.0%} of dataset", "🏘️", "teal"),
    ("Median price", money(view["price_lakh"].median()), f"average {money(view['price_lakh'].mean())}", "💰", "teal"),
    ("Median ₹ / sq ft", rupees(view["price_per_sqft"].median()), "price per square foot", "📐", "blue"),
    ("Premium share", f"{(view['segment'] == 'Premium').mean():.0%}", "priced ₹1.75 Cr and above", "⭐", "amber"),
])
st.write("")

r1, r2 = st.columns(2)
with r1:
    with st.container(border=True):
        fig = px.histogram(view, x="price_lakh", color="segment", nbins=45, color_discrete_map=SEGMENT_COLORS,
                           category_orders={"segment": SEGMENT_ORDER},
                           labels={"price_lakh": "Price (₹ lakh)", "segment": ""}, title="Price distribution")
        add_segment_lines(fig)
        fig.update_layout(bargap=.05)
        chart(fig, 360)
with r2:
    with st.container(border=True):
        x = st.selectbox("Compare price with", NUMERIC, index=0, format_func=lambda c: LABELS[c])
        fig = px.scatter(view, x=x, y="price_lakh", color="segment", opacity=.55, color_discrete_map=SEGMENT_COLORS,
                         category_orders={"segment": SEGMENT_ORDER},
                         labels={x: LABELS[x], "price_lakh": "Price (₹ lakh)", "segment": ""},
                         title=f"{LABELS[x]} vs price")
        if view[x].nunique() > 1:
            m, b0 = np.polyfit(view[x], view["price_lakh"], 1)
            xs = np.linspace(view[x].min(), view[x].max(), 50)
            fig.add_scatter(x=xs, y=m * xs + b0, mode="lines", name=f"Trend ({m:+.2f} L per unit)",
                            line=dict(color="#0F172A", width=2, dash="dash"))
        chart(fig, 300)

r3, r4 = st.columns(2)
with r3:
    with st.container(border=True):
        by_city = (view.groupby("city", observed=False)
                   .agg(price=("price_lakh", "median"), per_sqft=("price_per_sqft", "median"))
                   .reindex([c for c in FEATURE_SPEC["city"].options if c in set(view["city"])]).reset_index())
        fig = px.bar(by_city, x="city", y="per_sqft", text_auto=",.0f",
                     labels={"city": "City", "per_sqft": "Median ₹ per sq ft"}, title="Median price per sq ft by city")
        fig.update_traces(marker_color=TEAL, textposition="outside", cliponaxis=False)
        fig.update_layout(yaxis_range=[0, float(by_city["per_sqft"].max()) * 1.18])
        chart(fig, 360)
with r4:
    with st.container(border=True):
        cat = st.selectbox("Group by", CATEGORICAL, index=CATEGORICAL.index("property_type"),
                           format_func=lambda c: LABELS[c])
        fig = px.box(view, x=cat, y="price_lakh", color=cat, labels={cat: LABELS[cat], "price_lakh": "Price (₹ lakh)"},
                     title=f"Price by {LABELS[cat].lower()}")
        fig.update_layout(showlegend=False)
        chart(fig, 300)

with st.container(border=True):
    corr = view[NUMERIC + ["price_lakh"]].corr().round(2)
    names = [LABELS.get(c, "Price") for c in corr.columns]
    fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
                               text=corr.values, texttemplate="%{text:.2f}", showscale=False))
    fig.update_layout(title="Correlation matrix (numeric features)", yaxis_autorange="reversed")
    chart(fig, 430)

with st.expander(f"🔎 Browse filtered data ({len(view):,} rows)"):
    st.dataframe(view.round({"price_per_sqft": 0}), width="stretch", height=360, hide_index=True)
    st.download_button("Download filtered data", view.to_csv(index=False).encode(), "filtered_properties.csv",
                       icon=":material/download:")
footer()
