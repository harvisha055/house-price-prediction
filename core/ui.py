"""Streamlit UI layer: cached resources, design system (CSS) and reusable components."""
from __future__ import annotations

import html
import re

import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st

from . import APP_NAME, __version__
from .config import API_HOST, API_PORT, CATEGORICAL_FEATURES, DEFAULT_HOUSE, NUMERIC_FEATURES, SEGMENT_BANDS
from .data import load_dataset
from .db import init_db, seed_demo
from .ml import load_bundle

# --------------------------------------------------------------------------- palette & plotly theme
TEAL, NAVY, GREEN, RED, AMBER, SLATE, SKY, BLUE = ("#0D9488", "#0F2A44", "#10B981", "#EF4444", "#F59E0B",
                                                    "#64748B", "#0EA5E9", "#3B82F6")
SEGMENT_COLORS = {"Budget": SKY, "Mid-range": TEAL, "Premium": AMBER}
DEAL_COLORS = {"Good deal": GREEN, "Fair price": BLUE, "Overpriced": RED}
SEGMENT_ORDER = ["Budget", "Mid-range", "Premium"]
DEAL_ORDER = ["Good deal", "Fair price", "Overpriced"]
CUTS = {s: c for s, c in SEGMENT_BANDS if c > 0}  # {"Premium": 175, "Mid-range": 100}

_tpl = go.layout.Template(pio.templates["plotly_white"])
_tpl.layout.font = dict(family="Inter, Segoe UI, sans-serif", size=13, color="#0F172A")
_tpl.layout.title = dict(font=dict(size=15, color="#0F172A"), x=0.01, xanchor="left", xref="paper",
                         yref="container", y=0.97, yanchor="top")
_tpl.layout.colorway = [TEAL, SKY, AMBER, RED, "#8B5CF6", GREEN, "#EC4899"]
_tpl.layout.paper_bgcolor = "rgba(0,0,0,0)"
_tpl.layout.plot_bgcolor = "rgba(0,0,0,0)"
_tpl.layout.margin = dict(l=10, r=10, t=78, b=10)
_tpl.layout.hoverlabel = dict(bgcolor="white", font_size=12, bordercolor="#E2E8F0")
_tpl.layout.legend = dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title_text="",
                          font=dict(size=12))
_tpl.layout.xaxis = dict(gridcolor="#EEF2F7", zerolinecolor="#E2E8F0")
_tpl.layout.yaxis = dict(gridcolor="#EEF2F7", zerolinecolor="#E2E8F0")
pio.templates["estateiq"] = _tpl
pio.templates.default = "estateiq"
PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def chart(fig, height: int | None = None):
    fig.update_layout(legend_title_text="")
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def add_segment_lines(fig, axis: str = "x"):
    """Dotted lines at the Mid-range and Premium price cut-offs."""
    add = fig.add_vline if axis == "x" else fig.add_hline
    for seg, cut in CUTS.items():
        pos = ("top left" if seg == "Mid-range" else "top right") if axis == "x" else "top right"
        add(cut, line_dash="dot", line_color="#94A3B8", annotation_text=f"{seg} ₹{cut}L",
            annotation_position=pos, annotation_font_color=SLATE, annotation_font_size=11)


# --------------------------------------------------------------------------- formatting
def money(lakh: float, short: bool = False) -> str:
    """Format a price in lakh as ₹ lakh or ₹ crore (1 crore = 100 lakh)."""
    if lakh is None:
        return "-"
    lakh = float(lakh)
    if lakh >= 100:
        return f"₹{lakh / 100:.2f} Cr"
    return f"₹{lakh:.1f} L" if not short else f"₹{lakh:.0f} L"


def rupees(x: float) -> str:
    """Indian digit grouping, e.g. 7328 -> ₹7,328."""
    s = f"{int(round(float(x))):d}"
    if len(s) <= 3:
        return "₹" + s
    head, tail = s[:-3], s[-3:]
    head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
    return f"₹{head},{tail}"


def pct(p: float) -> str:
    return "<1%" if p < 0.01 else ">99%" if p > 0.99 else f"{p:.0%}"


# --------------------------------------------------------------------------- cached resources
@st.cache_data(show_spinner=False)
def get_data():
    return load_dataset()


@st.cache_resource(show_spinner="Loading machine-learning models...")
def get_bundle():
    bundle = load_bundle()
    init_db()
    seed_demo(bundle, get_data())
    return bundle


def reload_bundle():
    get_bundle.clear()
    return get_bundle()


@st.cache_data(ttl=10, show_spinner=False)
def api_status() -> dict | None:
    try:
        r = requests.get(f"http://{API_HOST}:{API_PORT}/health", timeout=0.6)
        return r.json() if r.ok else None
    except Exception:
        return None


# --------------------------------------------------------------------------- css
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
.block-container {padding-top: 4.2rem !important; padding-bottom: 3rem; max-width: 1380px;}
h1, h2, h3 {letter-spacing: -0.02em;}
[data-testid="stHeader"] {background: rgba(255,255,255,.85); backdrop-filter: blur(8px);
  border-bottom: 1px solid #E2E8F0;}

/* page header */
.ph {display:flex; align-items:center; justify-content:space-between; gap:1rem; margin: .2rem 0 1.1rem;}
.ph-left {display:flex; align-items:center; gap:.9rem;}
.ph-icon {width:46px; height:46px; border-radius:12px; display:flex; align-items:center; justify-content:center;
  font-size:1.45rem; background: linear-gradient(135deg,#F0FDFA,#ECFEFF); border:1px solid #CCFBF1;}
.ph h1 {font-size:1.65rem; font-weight:800; margin:0; padding:0; color:#0F172A; line-height:1.2;}
.ph p {margin:.15rem 0 0; color:#64748B; font-size:.95rem;}

/* hero */
.hero {position:relative; overflow:hidden; border-radius:20px; padding:1.8rem 2rem; color:#fff;
  background: radial-gradient(1200px 300px at 85% -20%, rgba(255,255,255,.18), transparent),
              linear-gradient(120deg,#0F2A44 0%,#115E59 55%,#0D9488 100%);
  box-shadow: 0 18px 40px -18px rgba(13,148,136,.55); margin-bottom: 1.2rem;}
.hero h1 {color:#fff; font-size:2rem; font-weight:800; margin:0;}
.hero p {color:#CCFBF1; margin:.4rem 0 0; font-size:1.02rem; max-width: 780px;}
.hero .chips {margin-top:1rem; display:flex; gap:.5rem; flex-wrap:wrap;}
.chip {background: rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.22); padding:.28rem .75rem;
  border-radius:999px; font-size:.8rem; font-weight:500; color:#fff;}

/* KPI cards */
.kpi {background:#fff; border:1px solid #E2E8F0; border-radius:16px; padding:1rem 1.15rem;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -12px rgba(15,23,42,.10); height:100%;
  transition: transform .15s ease, box-shadow .15s ease;}
.kpi:hover {transform: translateY(-2px); box-shadow: 0 1px 2px rgba(15,23,42,.05), 0 14px 30px -14px rgba(13,148,136,.30);}
.kpi-top {display:flex; align-items:center; justify-content:space-between;}
.kpi-label {color:#64748B; font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em;}
.kpi-icon {width:32px; height:32px; border-radius:9px; display:flex; align-items:center; justify-content:center; font-size:1rem;}
.kpi-value {font-size:1.85rem; font-weight:800; color:#0F172A; margin-top:.35rem; line-height:1.15;}
.kpi-sub {color:#64748B; font-size:.82rem; margin-top:.2rem;}
.kpi.compact {padding:.85rem .95rem;}
.kpi.compact .kpi-icon {display:none;}
.kpi.compact .kpi-label, .kpi.compact .kpi-sub {white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.kpi.compact .kpi-value {font-size:1.5rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.kpi.mini {padding:.7rem .8rem;}
.kpi.mini .kpi-icon {display:none;}
.kpi.mini .kpi-label {font-size:.7rem;}
.kpi.mini .kpi-value {font-size:1.15rem; white-space:nowrap;}
.kpi.mini .kpi-sub {font-size:.76rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.tone-teal .kpi-icon {background:#F0FDFA;} .tone-green .kpi-icon {background:#ECFDF5;}
.tone-red .kpi-icon {background:#FEF2F2;} .tone-amber .kpi-icon {background:#FFFBEB;} .tone-blue .kpi-icon {background:#EFF6FF;}
.tone-green .kpi-value {color:#059669;} .tone-red .kpi-value {color:#DC2626;} .tone-amber .kpi-value {color:#D97706;}
.tone-teal .kpi-value {color:#0F766E;} .tone-blue .kpi-value {color:#2563EB;}

/* pills & badges */
.pill {display:inline-flex; align-items:center; gap:.35rem; padding:.18rem .65rem; border-radius:999px;
  font-size:.78rem; font-weight:600;}
.pill-good-deal {background:#ECFDF5; color:#047857;} .pill-fair-price {background:#EFF6FF; color:#1D4ED8;}
.pill-overpriced {background:#FEF2F2; color:#B91C1C;}
.pill-budget {background:#F0F9FF; color:#0369A1;} .pill-mid-range {background:#F0FDFA; color:#0F766E;}
.pill-premium {background:#FFFBEB; color:#B45309;} .pill-neutral {background:#F1F5F9; color:#334155;}
.dot {width:7px; height:7px; border-radius:50%; display:inline-block;}

/* section title */
.sec {font-size:1.05rem; font-weight:700; color:#0F172A; margin: .2rem 0 .6rem; display:flex; align-items:center; gap:.45rem;}
.muted {color:#64748B; font-size:.88rem;}

/* action items */
.action {display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:.75rem .95rem;
  border:1px solid #E2E8F0; border-radius:12px; margin-bottom:.5rem; background:#fff;}
.action:hover {border-color:#99F6E4; background:#F8FFFE;}
.action .n {width:26px; height:26px; border-radius:8px; background:#F0FDFA; color:#0F766E; font-weight:700;
  display:flex; align-items:center; justify-content:center; font-size:.85rem; flex-shrink:0;}
.action .t {flex:1; font-weight:500; color:#0F172A;}
.action .g {font-weight:700; color:#059669; white-space:nowrap;}
.action .g.neg {color:#DC2626;}
.action .p {color:#64748B; font-size:.82rem; white-space:nowrap;}

/* callouts */
.callout {border-radius:12px; padding:.85rem 1rem; border:1px solid; font-size:.95rem;}
.callout.ok {background:#ECFDF5; border-color:#A7F3D0; color:#065F46;}
.callout.bad {background:#FEF2F2; border-color:#FECACA; color:#991B1B;}
.callout.info {background:#F0FDFA; border-color:#99F6E4; color:#115E59;}

/* status rows */
.status {display:flex; align-items:center; gap:.5rem; font-size:.85rem; color:#334155; padding:.2rem 0;}

/* containers */
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px !important;}
div[data-testid="stForm"] {border-radius:16px; background:#fff;}
[data-testid="stSidebar"] {border-right: 1px solid #E2E8F0;}
[data-testid="stMetricValue"] {font-weight:800;}
.stDownloadButton button, .stButton button {font-weight:600; border-radius:10px;}
footer {visibility:hidden;}
.foot {color:#94A3B8; font-size:.8rem; text-align:center; margin-top:2.5rem;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- components
def esc(x) -> str:
    return html.escape(str(x))


def page_header(icon: str, title: str, subtitle: str = ""):
    st.markdown(f'<div class="ph"><div class="ph-left"><div class="ph-icon">{icon}</div><div>'
                f'<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div></div></div>', unsafe_allow_html=True)


def kpi(label: str, value, sub: str = "", icon: str = "", tone: str = "teal", compact: bool | str = False) -> str:
    size = " mini" if compact == "mini" else " compact" if compact else ""
    return (f'<div class="kpi tone-{tone}{size}"><div class="kpi-top"><span class="kpi-label">{esc(label)}</span>'
            f'<span class="kpi-icon">{icon}</span></div><div class="kpi-value">{esc(value)}</div>'
            f'<div class="kpi-sub">{sub}</div></div>')


def kpi_row(items: list[tuple], compact: bool | str = False):
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        col.markdown(kpi(*item, compact=compact), unsafe_allow_html=True)


def pill(text, kind: str | None = None) -> str:
    if text is None or (isinstance(text, float) and text != text):
        return '<span class="pill pill-neutral">No asking price</span>'
    slug = re.sub(r"[^a-z0-9]+", "-", str(kind or text).lower()).strip("-")
    return f'<span class="pill pill-{slug}">{esc(text)}</span>'


def section(title: str, icon: str = ""):
    st.markdown(f'<div class="sec">{icon} {esc(title)}</div>', unsafe_allow_html=True)


def callout(text: str, kind: str = "info"):
    st.markdown(f'<div class="callout {kind}">{text}</div>', unsafe_allow_html=True)


def footer():
    st.markdown(f'<div class="foot">{APP_NAME} v{__version__} · House Price Prediction System · '
                'Built with Python, scikit-learn, FastAPI, Plotly & Streamlit</div>', unsafe_allow_html=True)


def price_gauge(price: float, reference: float, asking: float | None = None, title: str = "Fair market value (₹ lakh)",
                height: int = 280):
    top = max(400, (asking or 0) * 1.1, price * 1.2)
    gauge = {"axis": {"range": [0, top], "tickwidth": 0, "tickcolor": "#CBD5E1"},
             "bar": {"color": NAVY, "thickness": 0.28}, "bgcolor": "white", "borderwidth": 0,
             "steps": [{"range": [0, CUTS["Mid-range"]], "color": "#E0F2FE"},
                       {"range": [CUTS["Mid-range"], CUTS["Premium"]], "color": "#CCFBF1"},
                       {"range": [CUTS["Premium"], top], "color": "#FEF3C7"}]}
    if asking:
        gauge["threshold"] = {"line": {"color": RED, "width": 3}, "thickness": 0.85, "value": asking}
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=price,
        delta={"reference": reference, "suffix": " vs market avg", "font": {"size": 14}, "valueformat": ".1f"},
        number={"prefix": "₹", "suffix": "<span style='font-size:18px;color:#64748B'> L</span>", "font": {"size": 42},
                "valueformat": ".1f"},
        title={"text": title + (" · red line = asking price" if asking else ""), "font": {"size": 13, "color": SLATE}},
        gauge=gauge))
    fig.update_layout(height=height, margin=dict(l=25, r=25, t=50, b=0))
    return fig


# --------------------------------------------------------------------------- property input form
def house_inputs(prefix: str, values: dict | None = None, columns: int = 3) -> dict:
    """Render inputs for all features and return the chosen values."""
    values = {**DEFAULT_HOUSE, **(values or {})}
    out = {}
    cols = st.columns(columns)
    for i, f in enumerate(CATEGORICAL_FEATURES):
        key = f"{prefix}_{f.name}"
        if st.session_state.get(key) not in f.options:
            st.session_state[key] = values[f.name] if values[f.name] in f.options else f.default
        with cols[i % columns]:
            if len(f.options) <= 2:
                out[f.name] = st.segmented_control(f.label, list(f.options), key=key,
                                                   help=f.help or None) or f.default
            else:
                out[f.name] = st.selectbox(f.label, f.options, key=key, help=f.help or None)
    cols = st.columns(columns)
    for i, f in enumerate(NUMERIC_FEATURES):
        key = f"{prefix}_{f.name}"
        cast = int if float(f.step).is_integer() and float(f.min).is_integer() else float
        current = st.session_state.get(key, values[f.name])
        st.session_state[key] = cast(min(max(float(current), f.min), f.max))  # normalise type & range
        with cols[i % columns]:
            unit = f" ({f.unit})" if f.unit else ""
            out[f.name] = st.slider(f"{f.label}{unit}", cast(f.min), cast(f.max), step=cast(f.step),
                                    key=key, help=f.help or None)
    return out
