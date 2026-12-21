"""Scenario Studio: compare a property's current value with a what-if scenario."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.config import DEFAULT_HOUSE, FEATURE_SPEC, FEATURES, LABELS
from core.db import list_properties
from core.ml import predict_one, what_if
from core.ui import (BLUE, NAVY, SLATE, add_segment_lines, callout, chart, footer, get_bundle, kpi, money,
                     page_header, pill, rupees, section)

bundle = get_bundle()
page_header("🎛️", "Scenario Studio",
            "Pick a property, change its features, and see how the fair value would move.")

props = list_properties()
options = ["Example: family apartment", "Example: older house far from centre"] + [
    f"{r.property_code} · {r.title}" for r in props.itertuples()]
EXAMPLES = {
    "Example: family apartment": dict(DEFAULT_HOUSE),
    "Example: older house far from centre": dict(DEFAULT_HOUSE, property_type="Independent House", area_sqft=1600,
                                                 bedrooms=3, bathrooms=2, age_years=25, floor=0,
                                                 distance_to_center_km=26.0, furnishing="Unfurnished",
                                                 gated_society="No"),
}
SLIDERS = ["area_sqft", "bathrooms", "parking_spaces", "age_years", "distance_to_center_km"]

top = st.columns([2, 1])
choice = top[0].selectbox("Property", options, help="Properties come from the records database.")
if choice in EXAMPLES:
    base = EXAMPLES[choice]
else:
    row = props[props["property_code"] == choice.split(" · ")[0]].iloc[0]
    base = {f: row[f] for f in FEATURES}

# reset scenario controls when the property changes
if st.session_state.get("sc_property") != choice or "sc_area_sqft" not in st.session_state:
    st.session_state["sc_property"] = choice
    for f in SLIDERS:
        spec = FEATURE_SPEC[f]
        st.session_state[f"sc_{f}"] = (int if float(spec.step).is_integer() else float)(base[f])
    st.session_state["sc_furnishing"] = base["furnishing"]
    st.session_state["sc_near_metro"] = base["near_metro"]

before = predict_one(bundle, base)

left, right = st.columns([1, 1.5], gap="large")
with left:
    with st.container(border=True):
        section("Change the property", "🛠️")
        st.caption("Controls start at the property's current values.")
        scenario = dict(base)
        for f in SLIDERS:
            spec = FEATURE_SPEC[f]
            cast = int if float(spec.step).is_integer() else float
            scenario[f] = st.slider(f"{spec.label}  ·  now {float(base[f]):g}", cast(spec.min), cast(spec.max),
                                    step=cast(spec.step), key=f"sc_{f}")
        scenario["furnishing"] = st.segmented_control(
            "Furnishing", list(FEATURE_SPEC["furnishing"].options), key="sc_furnishing") or base["furnishing"]
        scenario["near_metro"] = st.segmented_control(
            "Near metro / transit (e.g. a new metro line)", ["Yes", "No"], key="sc_near_metro") or base["near_metro"]
        if st.button("Reset to current values", icon=":material/restart_alt:"):
            st.session_state.pop("sc_property", None)
            st.rerun()

after = predict_one(bundle, scenario)
d_price = after["predicted_price"] - before["predicted_price"]
d_pct = d_price / before["predicted_price"]

with right:
    a, b, c = st.columns(3)
    a.markdown(kpi("Current value", money(before["predicted_price"]),
                   f"{pill(before['predicted_segment'])} &nbsp;{rupees(before['price_per_sqft'])}/sq ft", "📍", "teal"),
               unsafe_allow_html=True)
    b.markdown(kpi("Scenario value", money(after["predicted_price"]),
                   f"{pill(after['predicted_segment'])} &nbsp;{rupees(after['price_per_sqft'])}/sq ft", "🚀",
                   "green" if d_price >= 0 else "red"), unsafe_allow_html=True)
    c.markdown(kpi("Change", f"{d_price:+.1f} L", f"{d_pct:+.1%} · segment {before['predicted_segment']} → "
                   f"{after['predicted_segment']}", "📈",
                   "green" if d_price > 0 else "red" if d_price < 0 else "teal"), unsafe_allow_html=True)
    st.write("")
    if after["predicted_segment"] != before["predicted_segment"]:
        callout(f"🏷️ <b>This scenario moves the property from {before['predicted_segment']} to "
                f"{after['predicted_segment']}.</b>", "ok" if d_price > 0 else "bad")
    elif d_price > 0.5:
        callout(f"✅ This scenario adds about <b>₹{d_price:.1f} lakh</b> to the fair value.", "ok")
    elif d_price < -0.5:
        callout(f"📉 This scenario lowers the fair value by about <b>₹{-d_price:.1f} lakh</b>.", "bad")
    else:
        callout("ℹ️ Adjust the controls on the left to build a scenario.", "info")

    with st.container(border=True):
        changed = [f for f in FEATURES if scenario[f] != base[f]]
        fig = go.Figure()
        for label, res, color in [("Current", before, "#CBD5E1"), ("Scenario", after, NAVY)]:
            fig.add_bar(x=[label], y=[res["predicted_price"]], name=label, marker_color=color,
                        error_y=dict(type="data", symmetric=False,
                                     array=[res["price_high"] - res["predicted_price"]],
                                     arrayminus=[res["predicted_price"] - res["price_low"]], color=SLATE),
                        text=[money(res["predicted_price"])], textposition="inside", insidetextanchor="start",
                        textfont=dict(color="white" if label == "Scenario" else "#0F172A"))
        add_segment_lines(fig, "y")
        fig.update_layout(title="Current vs scenario (with 80% price range)" +
                          (f" · changed: {', '.join(LABELS[f] for f in changed)}" if changed else ""),
                          yaxis_title="Fair value (₹ lakh)", showlegend=False)
        chart(fig, 320)

st.write("")
with st.container(border=True):
    section("Explore one feature in detail", "🔬")
    f1, f2 = st.columns([1, 3])
    feat = f1.radio("Feature", ["area_sqft", "distance_to_center_km", "age_years", "bedrooms", "bathrooms",
                                "floor", "parking_spaces"], format_func=lambda f: LABELS[f])
    spec = FEATURE_SPEC[feat]
    grid = np.linspace(spec.min, spec.max, 41)
    if float(spec.step).is_integer():
        grid = np.unique(np.round(grid))
    curve = what_if(bundle, scenario, feat, grid)
    fig = go.Figure()
    fig.add_scatter(x=curve[feat], y=curve["price"], name="Fair value (₹ L)", line=dict(color=NAVY, width=3))
    fig.add_scatter(x=curve[feat], y=curve["price_per_sqft"] / 1000, name="₹ per sq ft (thousands)", yaxis="y2",
                    line=dict(color=BLUE, width=3, dash="dash"))
    add_segment_lines(fig, "y")
    fig.add_vline(x=scenario[feat], line_dash="dot", line_color=SLATE, annotation_text="Scenario")
    fig.update_layout(title=f"Effect of {spec.label.lower()} (other features from the scenario)",
                      xaxis_title=spec.label + (f" ({spec.unit})" if spec.unit else ""),
                      yaxis=dict(title="Fair value (₹ lakh)", rangemode="tozero"),
                      yaxis2=dict(title="₹ per sq ft (thousands)", overlaying="y", side="right", showgrid=False,
                                  rangemode="tozero"))
    with f2:
        chart(fig, 380)
    slope = (curve["price"].iloc[-1] - curve["price"].iloc[0]) / (curve[feat].iloc[-1] - curve[feat].iloc[0])
    unit = spec.unit or "unit"
    f1.markdown(f'<div class="callout info">Each extra {"100 sq ft" if feat == "area_sqft" else unit} changes the '
                f'value by about <b>₹{slope * (100 if feat == "area_sqft" else 1):+.1f} lakh</b>.</div>',
                unsafe_allow_html=True)
footer()
