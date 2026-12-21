"""Valuation: single-property price prediction with explanation, deal check, value boosters and reports."""
import json

import plotly.graph_objects as go
import streamlit as st

from core.config import DEFAULT_HOUSE, FEATURES, LABELS
from core.db import get_property, next_code, upsert_property
from core.ml import deal_for, explain, predict_one, segment_probabilities, sensitivity, value_boosters
from core.report import property_report
from core.ui import (GREEN, NAVY, RED, SEGMENT_COLORS, SEGMENT_ORDER, callout, chart, esc, footer, get_bundle,
                     house_inputs, kpi_row, money, page_header, pct, price_gauge, rupees, section)

bundle = get_bundle()
page_header("🏡", "Property valuation",
            "Describe a property. Its fair value, price drivers and upgrade ideas update instantly.")

PROFILES = {
    "Custom": None,
    "Starter flat": dict(city="Pune", property_type="Apartment", area_sqft=650, bedrooms=1, bathrooms=1,
                         age_years=12, floor=3, distance_to_center_km=18.0, parking_spaces=0,
                         furnishing="Unfurnished", gated_society="No", near_metro="No"),
    "Family home": dict(DEFAULT_HOUSE),
    "Luxury villa": dict(city="Bengaluru", property_type="Villa", area_sqft=3400, bedrooms=5, bathrooms=5,
                         age_years=3, floor=1, distance_to_center_km=14.0, parking_spaces=3,
                         furnishing="Furnished", gated_society="Yes", near_metro="Yes"),
}

# Load a property sent from the Properties page
if code := st.session_state.pop("edit_property", None):
    rec = get_property(code)
    if rec:
        for f in FEATURES:
            st.session_state[f"p_{f}"] = rec[f]
        st.session_state["p_name"], st.session_state["p_code"] = rec["title"], rec["property_code"]
        st.session_state["p_locality"] = rec["locality"]
        st.session_state["p_asking"] = float(rec["asking_price_lakh"] or 0.0)
        st.session_state["p_profile"] = None


def apply_profile():
    prof = PROFILES.get(st.session_state.get("p_profile"))
    if prof:
        for k, v in {**DEFAULT_HOUSE, **prof}.items():
            st.session_state[f"p_{k}"] = v


st.session_state.setdefault("p_code", next_code())
st.session_state.setdefault("p_name", "")
st.session_state.setdefault("p_locality", "")
st.session_state.setdefault("p_asking", 0.0)

left, right = st.columns([1, 1.35], gap="large")
with left:
    with st.container(border=True):
        section("Listing", "🏷️")
        a, b, c = st.columns([1.5, 1, 1])
        a.text_input("Title", key="p_name", placeholder="e.g. 2 BHK Apartment, Satellite")
        b.text_input("Property ID", key="p_code")
        c.text_input("Locality", key="p_locality", placeholder="e.g. Satellite")
        d, _ = st.columns([1, 1.2])
        d.number_input("Asking price (₹ lakh)", min_value=0.0, max_value=2000.0, step=1.0, key="p_asking",
                       help="Optional. Leave 0 if there is no asking price; otherwise the deal check compares it "
                            "with the fair value.")
        st.segmented_control("Quick profile", list(PROFILES), key="p_profile", on_change=apply_profile,
                             help="Load an example property, then fine-tune any value.")
    with st.container(border=True):
        section("Property features", "🧱")
        house = house_inputs("p", columns=2)

result = predict_one(bundle, house)
contrib = explain(bundle, house)
boosters, improved = value_boosters(bundle, house)
probs = segment_probabilities(bundle, house)
price = result["predicted_price"]
asking = float(st.session_state["p_asking"] or 0) or None
deal = deal_for(asking, price) if asking else None

with right:
    kpi_row([
        ("Fair value", money(price), f"range {result['price_low']:.0f}–{result['price_high']:.0f} L", "💰", "teal"),
        ("Per sq ft", rupees(result["price_per_sqft"]), f"{int(house['area_sqft'])} sq ft", "📐", "blue"),
        ("Segment", result["predicted_segment"], f"{pct(result['segment_confidence'])} confidence", "🏷️", "amber"),
        ("Deal check", f"{asking / price - 1:+.0%}" if asking else "—",
         f"{deal} · asking {money(asking)}" if asking else "add an asking price", "⚖️",
         {"Good deal": "green", "Fair price": "blue", "Overpriced": "red"}.get(deal, "teal")),
    ], compact=True)
    st.write("")
    with st.container(border=True):
        g, msg = st.columns([1.1, 1])
        with g:
            chart(price_gauge(price, bundle["market_average"], asking), 270)
        with msg:
            st.write("")
            if deal == "Good deal":
                callout(f"✅ <b>Good deal.</b> The asking price is {1 - asking / price:.0%} below the fair value "
                        f"of {money(price)}.", "ok")
            elif deal == "Overpriced":
                callout(f"🚨 <b>Overpriced.</b> The asking price is {asking / price - 1:.0%} above the fair value. "
                        f"A fair offer would be around {money(price)}.", "bad")
            elif deal == "Fair price":
                callout(f"⚖️ <b>Fairly priced.</b> The asking price is within 10% of the fair value "
                        f"({asking / price - 1:+.0%}).", "info")
            else:
                callout(f"💡 Estimated market value is <b>{money(price)}</b>. 8 out of 10 similar homes sell "
                        f"between {money(result['price_low'])} and {money(result['price_high'])}.", "info")
            st.write("")
            if not boosters.empty and improved["predicted_price"] > price:
                st.markdown(f'<div class="muted">Profitable upgrades could raise the value to '
                            f'<b style="color:#059669">{money(improved["predicted_price"])}</b> '
                            f'({improved["predicted_segment"]} segment).</div>', unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["🧠 What drives the price?", "🔨 Value boosters", "🎚️ Sensitivity", "🏷️ Segment"])
    with t1:
        top = contrib.head(7)
        other = contrib.iloc[7:].sum()
        labels = [LABELS[i] for i in top.index] + (["Other features"] if len(contrib) > 7 else [])
        vals = list(top.values) + ([other] if len(contrib) > 7 else [])
        total = bundle["baseline"] + sum(vals)
        fig = go.Figure(go.Waterfall(
            orientation="h", measure=["absolute"] + ["relative"] * len(vals) + ["total"],
            y=["Average property"] + labels + ["This property"],
            x=[bundle["baseline"]] + vals + [0],
            text=[f"{bundle['baseline']:.1f}"] + [f"{v:+.1f}" for v in vals] + [f"{total:.1f}"],
            textposition="outside", cliponaxis=False,
            increasing={"marker": {"color": GREEN}}, decreasing={"marker": {"color": RED}},
            totals={"marker": {"color": NAVY}}, connector={"line": {"color": "#CBD5E1"}}))
        running = [bundle["baseline"]]
        for v in vals:
            running.append(running[-1] + v)
        lo, hi = min(running), max(running)
        pad = (hi - lo) * 0.25 + 10
        fig.update_layout(title="From the average property to this valuation (₹ lakh)",
                          xaxis_range=[max(0, lo - pad), hi + pad], yaxis_autorange="reversed", showlegend=False)
        chart(fig, 400)
        st.caption("Each bar shows how many lakh a feature adds (green) or removes (red) compared with an average "
                   "property in the dataset. Values come directly from the linear model, so they add up exactly.")
    with t2:
        if boosters.empty:
            callout("🌟 No simple upgrades apply. The property already has the main value-adding features.", "ok")
        else:
            for i, r in boosters.iterrows():
                st.markdown(f'<div class="action"><div class="n">{i + 1}</div><div class="t">{esc(r["action"])}'
                            f'<div class="muted">{LABELS[r["feature"]]}: {r["from"]} → {r["to"]} · est. cost '
                            f'₹{r["cost"]:.1f} L</div></div>'
                            f'<div class="g">+₹{r["value_gain"]:.1f} L</div>'
                            f'<div class="g{" neg" if r["net_gain"] < 0 else ""}">net {r["net_gain"]:+.1f} L</div>'
                            '</div>', unsafe_allow_html=True)
            st.caption("Value added is estimated by the model one upgrade at a time. Costs are rough market "
                       "estimates. Upgrades with a negative net gain cost more than the value they add.")
    with t3:
        sens = sensitivity(bundle, house)
        fig = go.Figure()
        fig.add_bar(y=sens["label"], x=sens["down"], orientation="h", name="Lower", marker_color=RED,
                    hovertemplate="%{y}: %{x:+.1f} L<extra>lower</extra>")
        fig.add_bar(y=sens["label"], x=sens["up"], orientation="h", name="Higher", marker_color=GREEN,
                    hovertemplate="%{y}: %{x:+.1f} L<extra>higher</extra>")
        fig.update_layout(barmode="overlay", title="Price change if each feature moves 15% of its range",
                          xaxis_title="Change in fair value (₹ lakh)")
        chart(fig, 380)
    with t4:
        fig = go.Figure(go.Bar(x=probs.values, y=SEGMENT_ORDER, orientation="h",
                               marker_color=[SEGMENT_COLORS[s] for s in SEGMENT_ORDER],
                               text=[pct(p) for p in probs.values], textposition="outside", cliponaxis=False))
        fig.update_layout(title=f"Segment probabilities ({bundle['meta']['best_classifier']})",
                          xaxis=dict(range=[0, 1.15], tickformat=".0%"), yaxis_autorange="reversed")
        chart(fig, 300)
        st.caption("Budget: under ₹1 Cr · Mid-range: ₹1–1.75 Cr · Premium: ₹1.75 Cr and above.")

st.write("")
with st.container(border=True):
    a, b, c, d = st.columns([1.3, 1, 1, 1])
    a.markdown('<div class="sec">💾 Save & share</div><div class="muted">Store this property in the records '
               'database or download a valuation report.</div>', unsafe_allow_html=True)
    name = st.session_state["p_name"].strip() or f"{house['bedrooms']} BHK {house['property_type']}, {house['city']}"
    code = st.session_state["p_code"].strip() or next_code()
    if b.button("Save to records", type="primary", icon=":material/save:", width="stretch"):
        upsert_property(code, name, house, result, locality=st.session_state["p_locality"].strip(),
                        asking_price=asking, source="valuation", model_version=bundle["meta"].get("version"))
        st.toast(f"Saved {name} ({code})", icon="✅")
    pdf = property_report(name, code, house, result, contrib, boosters, improved, bundle["meta"], asking, deal)
    c.download_button("PDF report", pdf, f"{code}_valuation.pdf", "application/pdf", icon=":material/picture_as_pdf:",
                      width="stretch")
    d.download_button("JSON", json.dumps({"property_code": code, "title": name, "features": house,
                                          "asking_price_lakh": asking, "deal": deal, "valuation": result},
                                         indent=2, default=str),
                      f"{code}.json", "application/json", icon=":material/data_object:", width="stretch")
footer()
