"""Dashboard: overview of saved properties, deals and recent activity."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import APP_NAME
from core.db import history, list_properties
from core.ui import (DEAL_COLORS, DEAL_ORDER, SEGMENT_COLORS, SEGMENT_ORDER, api_status, chart, footer, get_bundle,
                     kpi_row, money, pill, rupees, section)

bundle = get_bundle()
meta = bundle["meta"]
props = list_properties()
api = api_status()

st.markdown(f"""
<div class="hero">
  <h1>Welcome to {APP_NAME} 🏠</h1>
  <p>Estimate the fair market value of any home in seconds, see <b>what drives the price</b>, check whether an
     asking price is a good deal, and find the upgrades that add the most value.</p>
  <div class="chips">
    <span class="chip">🤖 {meta['best_regressor']} · R² {meta['r2']:.2f}</span>
    <span class="chip">🎯 avg error ±₹{meta['mae']:.1f} L ({meta['mape']:.0%})</span>
    <span class="chip">🏷️ {meta['best_classifier']} · {meta['accuracy']:.1%} segment accuracy</span>
    <span class="chip">🧪 Model v{meta.get('version', 1)}</span>
    <span class="chip">{'🟢 API online' if api else '⚪ API offline'}</span>
  </div>
</div>""", unsafe_allow_html=True)

if props.empty:
    st.info("No properties yet. Value one on the **Valuation** page or upload listings on **Batch Upload**.")
    st.page_link("views/predict.py", label="Make your first valuation", icon=":material/arrow_forward:")
    st.stop()

n = len(props)
priced = props.dropna(subset=["deal_verdict"])
good = int((priced["deal_verdict"] == "Good deal").sum())
over = int((priced["deal_verdict"] == "Overpriced").sum())
kpi_row([
    ("Properties tracked", f"{n}", f"{props['city'].nunique()} cities · {props['locality'].nunique()} localities",
     "🏘️", "teal"),
    ("Total fair value", money(props["predicted_price"].sum()), f"average {money(props['predicted_price'].mean())}",
     "💰", "teal"),
    ("Avg price / sq ft", rupees(props["price_per_sqft"].mean()), f"market benchmark {money(bundle['market_average'])}",
     "📐", "blue"),
    ("Good deals", f"{good}", f"{over} overpriced · {len(priced)} with asking price", "🏷️", "green"),
])
st.write("")

c1, c2, c3 = st.columns([1, 1.25, 1.25])
with c1:
    with st.container(border=True):
        counts = props["predicted_segment"].value_counts().reindex(SEGMENT_ORDER).fillna(0)
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.68, sort=False,
                               marker=dict(colors=[SEGMENT_COLORS[k] for k in counts.index],
                                           line=dict(color="white", width=3)),
                               textinfo="none", hovertemplate="%{label}: %{value} properties<extra></extra>"))
        fig.update_layout(title="Price segments", showlegend=True,
                          annotations=[dict(text=f"<b style='font-size:26px'>{n}</b><br><span style='color:#64748B'>homes</span>",
                                            showarrow=False)])
        chart(fig, 300)
with c2:
    with st.container(border=True):
        fig = px.box(props, x="city", y="price_per_sqft", color="city", points="all",
                     labels={"city": "City", "price_per_sqft": "₹ per sq ft"}, title="Price per sq ft by city")
        fig.update_layout(showlegend=False)
        chart(fig, 300)
with c3:
    with st.container(border=True):
        fig = px.scatter(priced, x="predicted_price", y="asking_price_lakh", color="deal_verdict",
                         color_discrete_map=DEAL_COLORS, hover_name="title",
                         category_orders={"deal_verdict": DEAL_ORDER},
                         labels={"predicted_price": "Fair value (₹ L)", "asking_price_lakh": "Asking price (₹ L)",
                                 "deal_verdict": "Deal"}, title="Asking price vs fair value")
        hi = float(max(priced["predicted_price"].max(), priced["asking_price_lakh"].max())) if len(priced) else 300
        fig.add_scatter(x=[0, hi], y=[0, hi], mode="lines", line=dict(color="#94A3B8", dash="dash"), name="Fair")
        fig.update_traces(marker=dict(size=10, line=dict(color="white", width=1)), selector=dict(mode="markers"))
        chart(fig, 300)

left, right = st.columns([1.5, 1])
with left:
    with st.container(border=True):
        section("Best deals right now", "🏷️")
        watch = priced.assign(gap=priced["asking_price_lakh"] / priced["predicted_price"] - 1).sort_values("gap").head(8)
        st.dataframe(
            watch[["property_code", "title", "asking_price_lakh", "predicted_price", "gap", "deal_verdict"]],
            hide_index=True, width="stretch",
            column_config={
                "property_code": "ID", "title": "Property", "city": "City",
                "asking_price_lakh": st.column_config.NumberColumn("Asking (₹ L)", format="%.1f"),
                "predicted_price": st.column_config.NumberColumn("Fair value (₹ L)", format="%.1f"),
                "gap": st.column_config.NumberColumn("vs fair", format="percent"),
                "deal_verdict": "Deal"})
        st.page_link("views/properties.py", label="Open all property records", icon=":material/arrow_forward:")
with right:
    with st.container(border=True):
        section("Recent activity", "🕒")
        log = history(limit=7)
        names = dict(zip(props["property_code"], props["title"]))
        if log.empty:
            st.caption("No activity yet.")
        for _, r in log.iterrows():
            st.markdown(
                f'<div class="action"><div class="t">{names.get(r["property_code"], r["property_code"])}'
                f'<div class="muted">{r["created_at"].replace("T", " ")[:16]} · {r["source"]}</div></div>'
                f'<div class="p">{money(r["predicted_price"])}</div>'
                f'{pill(r["predicted_segment"])}</div>', unsafe_allow_html=True)

st.write("")
q1, q2, q3, q4 = st.columns(4)
q1.page_link("views/predict.py", label="Value a property", icon=":material/real_estate_agent:")
q2.page_link("views/scenarios.py", label="Try what-if scenarios", icon=":material/tune:")
q3.page_link("views/batch.py", label="Upload a listings CSV", icon=":material/upload_file:")
q4.page_link("views/model.py", label="Check model health", icon=":material/monitor_heart:")
footer()
