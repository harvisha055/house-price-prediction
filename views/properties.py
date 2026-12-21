"""Properties: records database with search, filters, details, valuation history and reports."""
import plotly.graph_objects as go
import streamlit as st

from core.config import FEATURES, LABELS
from core.db import delete_property, history, list_properties, upsert_property
from core.ml import deal_for, explain, predict_one, value_boosters
from core.report import property_report
from core.ui import (NAVY, RED, chart, footer, get_bundle, kpi_row, money, page_header, pill, rupees, section)

bundle = get_bundle()
page_header("🏘️", "Property records", "Search, filter and follow up every property you have valued.")

df = list_properties()
if df.empty:
    st.info("No properties saved yet.")
    st.page_link("views/predict.py", label="Value a property", icon=":material/add:")
    st.stop()

with st.container(border=True):
    a, b, c, d, e = st.columns([1.8, 1.1, 1.1, 1.1, 1])
    q = a.text_input("Search", placeholder="Title, locality or ID", label_visibility="collapsed",
                     icon=":material/search:")
    cities = b.multiselect("City", sorted(df["city"].unique()), placeholder="All cities", label_visibility="collapsed")
    segs = c.multiselect("Segment", ["Budget", "Mid-range", "Premium"], placeholder="All segments",
                         label_visibility="collapsed")
    deals = d.multiselect("Deal", ["Good deal", "Fair price", "Overpriced"], placeholder="All deals",
                          label_visibility="collapsed")
    if e.button("New valuation", icon=":material/add_home:", width="stretch", type="primary"):
        for k in [k for k in st.session_state if k.startswith("p_")]:
            del st.session_state[k]
        st.switch_page("views/predict.py")

view = df.copy()
if q:
    view = view[view["title"].str.contains(q, case=False) | view["property_code"].str.contains(q, case=False)
                | view["locality"].str.contains(q, case=False)]
if cities:
    view = view[view["city"].isin(cities)]
if segs:
    view = view[view["predicted_segment"].isin(segs)]
if deals:
    view = view[view["deal_verdict"].isin(deals)]

kpi_row([
    ("Showing", f"{len(view)}", f"of {len(df)} properties", "🏘️", "teal"),
    ("Total value", money(view["predicted_price"].sum()) if len(view) else "-", "fair value of the selection", "💰",
     "teal"),
    ("Good deals", f"{int((view['deal_verdict'] == 'Good deal').sum())}", "asking ≥ 10% below fair value", "🏷️",
     "green"),
    ("Overpriced", f"{int((view['deal_verdict'] == 'Overpriced').sum())}", "asking ≥ 10% above fair value", "⚠️",
     "red"),
])
st.write("")

table_col, detail_col = st.columns([1.55, 1], gap="large")
with table_col:
    with st.container(border=True):
        section("Records", "📋")
        st.caption("Click a row to open the property's details.")
        sel = st.dataframe(
            view[["property_code", "title", "city", "predicted_price", "asking_price_lakh", "price_per_sqft",
                  "predicted_segment", "deal_verdict"]],
            hide_index=True, width="stretch", height=470, on_select="rerun", selection_mode="single-row",
            key="properties_table",
            column_config={
                "property_code": "ID", "title": "Property", "city": "City",
                "predicted_price": st.column_config.NumberColumn("Fair (₹ L)", format="%.1f"),
                "asking_price_lakh": st.column_config.NumberColumn("Asking (₹ L)", format="%.1f"),
                "price_per_sqft": st.column_config.NumberColumn("₹/sq ft", format="%.0f"),
                "predicted_segment": st.column_config.TextColumn("Segment", width=85),
                "deal_verdict": st.column_config.TextColumn("Deal", width=85)})
        st.download_button("Export to CSV", view.to_csv(index=False).encode(), "properties.csv", "text/csv",
                           icon=":material/download:")

rows = sel.selection.rows if sel and sel.selection else []
code = view.iloc[rows[0]]["property_code"] if rows else (view.iloc[0]["property_code"] if len(view) else None)

with detail_col:
    if code is None:
        st.info("No properties match the filters.")
    else:
        rec = df[df["property_code"] == code].iloc[0]
        house = {f: rec[f] for f in FEATURES}
        current = predict_one(bundle, house)
        asking = rec["asking_price_lakh"] if rec["asking_price_lakh"] == rec["asking_price_lakh"] else None
        deal = deal_for(asking, current["predicted_price"]) if asking else None
        with st.container(border=True):
            st.markdown(f'<div class="sec">🏠 {rec["title"]}</div><div class="muted">{code} · {rec["locality"] or "-"}, '
                        f'{rec["city"]} · updated {str(rec["updated_at"])[:16].replace("T", " ")}</div>',
                        unsafe_allow_html=True)
            st.write("")
            diff = current["predicted_price"] - rec["predicted_price"]
            kpi_row([
                ("Fair value", money(current["predicted_price"]),
                 f"{diff:+.1f} L vs saved" if abs(diff) >= 0.05 else "up to date", "", "teal"),
                ("Per sq ft", rupees(current["price_per_sqft"]), f"{int(house['area_sqft'])} sq ft", "", "blue"),
                ("Asking", money(asking) if asking else "-", f"{asking / current['predicted_price'] - 1:+.0%} vs fair"
                 if asking else "not given", "", "teal"),
            ], compact="mini")
            st.write("")
            st.markdown(f'Segment: {pill(current["predicted_segment"])} &nbsp; Deal: {pill(deal)}',
                        unsafe_allow_html=True)

            with st.expander("Features", expanded=False):
                st.dataframe({"Feature": [LABELS[f] for f in FEATURES], "Value": [str(house[f]) for f in FEATURES]},
                             hide_index=True, width="stretch")
            hist = history(code)
            if len(hist) > 1:
                h = hist.iloc[::-1]
                fig = go.Figure(go.Scatter(x=h["created_at"], y=h["predicted_price"], mode="lines+markers",
                                           name="Fair value", line=dict(color=NAVY, width=3)))
                if h["asking_price_lakh"].notna().any():
                    fig.add_scatter(x=h["created_at"], y=h["asking_price_lakh"], mode="lines+markers", name="Asking",
                                    line=dict(color=RED, width=2, dash="dot"))
                fig.update_layout(title="Valuation history (₹ lakh)")
                chart(fig, 220)
            else:
                st.caption(f"Valuation history: {len(hist)} record(s). Re-value the property to track changes.")

            boosters, improved = value_boosters(bundle, house)
            pdf = property_report(rec["title"], code, house, current, explain(bundle, house), boosters, improved,
                                  bundle["meta"], asking, deal)
            b1, b2 = st.columns(2)
            b1.download_button("PDF report", pdf, f"{code}_valuation.pdf", "application/pdf",
                               icon=":material/picture_as_pdf:", width="stretch")
            if b2.button("Edit / re-value", icon=":material/edit:", width="stretch"):
                for k in [k for k in st.session_state if k.startswith("p_")]:
                    del st.session_state[k]
                st.session_state["edit_property"] = code
                st.switch_page("views/predict.py")
            b3, b4 = st.columns(2)
            if b3.button("Re-score", icon=":material/refresh:", width="stretch"):
                upsert_property(code, rec["title"], house, current, locality=rec["locality"], asking_price=asking,
                                notes=rec["notes"], source="rescore", model_version=bundle["meta"].get("version"))
                st.toast("Valuation refreshed", icon="🔄")
                st.rerun()
            with b4.popover("Delete", icon=":material/delete:", width="stretch"):
                st.write(f"Delete **{rec['title']}** ({code})? This cannot be undone.")
                if st.button("Yes, delete", type="primary", key="confirm_delete"):
                    delete_property(code)
                    st.toast(f"Deleted {code}", icon="🗑️")
                    st.rerun()
footer()
