"""Model: model card, evaluation metrics, diagnostics and retraining."""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.config import LABELS, SEGMENTS
from core.ml import save_bundle, train
from core.ui import (GREEN, NAVY, SEGMENT_COLORS, TEAL, chart, footer, get_bundle, kpi_row, page_header,
                     reload_bundle, section)

bundle = get_bundle()
meta = bundle["meta"]
page_header("🧠", "Model performance & monitoring",
            "How the models were trained, how well they value unseen properties, and how to retrain them.")

reg_best, cls_best = bundle["reg_table"].iloc[0], bundle["cls_table"].iloc[0]
kpi_row([
    ("Price model", meta["best_regressor"], f"version {meta.get('version', 1)}", "🤖", "teal"),
    ("R² (test)", f"{reg_best['R²']:.3f}", f"5-fold CV {reg_best['CV R²']:.3f} ± {reg_best['CV R² std']:.3f}", "📐", "teal"),
    ("Avg error", f"±₹{reg_best['MAE']:.1f} L", f"MAE · {reg_best['MAPE']:.1%} MAPE · RMSE {reg_best['RMSE']:.1f}", "🎯",
     "blue"),
    ("Segment accuracy", f"{cls_best['Accuracy']:.1%}", f"{meta['best_classifier']} · AUC {cls_best['ROC AUC']:.3f}",
     "🏷️", "green"),
], compact=True)
st.write("")

tab_cmp, tab_diag, tab_card = st.tabs(["📊 Model comparison", "🩺 Diagnostics", "🪪 Model card & retraining"])

with tab_cmp:
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            section("Regression: predict the price", "📈")
            st.dataframe(bundle["reg_table"].style.format(
                {"R²": "{:.3f}", "MAE": "{:.2f}", "RMSE": "{:.2f}", "MAPE": "{:.1%}", "CV R²": "{:.3f}",
                 "CV R² std": "{:.3f}"})
                .highlight_max(subset=["R²", "CV R²"], color="#D1FAE5")
                .highlight_min(subset=["MAE", "RMSE", "MAPE"], color="#D1FAE5"), hide_index=True, width="stretch")
            rt = bundle["reg_table"]
            fig = go.Figure(go.Bar(x=rt["Model"], y=rt["CV R²"], error_y=dict(type="data", array=rt["CV R² std"]),
                                   marker_color=[TEAL if m == meta["best_regressor"] else "#99F6E4" for m in rt["Model"]],
                                   text=[f"{v:.3f}" for v in rt["CV R²"]], textposition="outside", cliponaxis=False))
            fig.update_layout(title="5-fold cross-validated R²", yaxis_range=[0, 1.05])
            chart(fig, 300)
    with b:
        with st.container(border=True):
            section("Classification: predict the price segment", "🏷️")
            st.dataframe(bundle["cls_table"].style.format(
                {c: "{:.1%}" if c in ("Accuracy", "CV accuracy") else "{:.3f}" for c in bundle["cls_table"].columns[1:]})
                .highlight_max(subset=["Accuracy", "ROC AUC", "F1 (macro)"], color="#D1FAE5"),
                hide_index=True, width="stretch")
            ct = bundle["cls_table"]
            fig = go.Figure()
            for col, color in [("Accuracy", TEAL), ("F1 (macro)", "#5EEAD4"), ("ROC AUC", NAVY)]:
                fig.add_bar(x=ct["Model"], y=ct[col], name=col, marker_color=color)
            fig.update_layout(barmode="group", title="Classifier metrics (test set)", yaxis_range=[0, 1.05])
            chart(fig, 300)
    st.caption(f"Trained on {bundle['n_train']} properties and tested on {bundle['n_test']} unseen properties "
               "(80/20 split stratified by segment). The best model of each type is selected automatically. "
               "Linear models win because price grows almost linearly with area, rooms and location premiums.")

with tab_diag:
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            imp = bundle["importance"][::-1]
            fig = go.Figure(go.Bar(x=imp.values, y=[LABELS[i] for i in imp.index], orientation="h",
                                   marker=dict(color=imp.values, colorscale=[[0, "#99F6E4"], [1, TEAL]]),
                                   text=[f"{v:.0%}" for v in imp.values], textposition="outside", cliponaxis=False))
            fig.update_layout(title="Feature importance (Random Forest)", xaxis_tickformat=".0%",
                              xaxis_range=[0, float(imp.max()) * 1.18])
            chart(fig, 380)
    with b:
        with st.container(border=True):
            fig = go.Figure()
            for seg in SEGMENTS:
                fpr, tpr, auc = bundle["roc"][seg]
                fig.add_scatter(x=fpr, y=tpr, line=dict(color=SEGMENT_COLORS[seg], width=3), name=f"{seg} (AUC {auc:.3f})")
            fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(color="#94A3B8", dash="dash"), name="Random guess")
            fig.update_layout(title="ROC curves (one segment vs the rest)", xaxis_title="False positive rate",
                              yaxis_title="True positive rate")
            chart(fig, 380)
    c, d, e = st.columns(3)
    with c:
        with st.container(border=True):
            ap = pd.DataFrame({"Actual": bundle["test_actual"], "Predicted": bundle["test_pred"],
                               "Segment": bundle["test_segment"]})
            fig = px.scatter(ap, x="Actual", y="Predicted", color="Segment", opacity=.7,
                             color_discrete_map=SEGMENT_COLORS, category_orders={"Segment": list(SEGMENTS)},
                             title="Actual vs predicted price (₹ L)")
            hi = float(max(ap["Actual"].max(), ap["Predicted"].max()))
            fig.add_scatter(x=[0, hi], y=[0, hi], mode="lines", line=dict(color="#0F172A", dash="dash"), name="Perfect")
            chart(fig, 330)
    with d:
        with st.container(border=True):
            resid = bundle["test_pred"] - bundle["test_actual"]
            fig = px.histogram(x=resid, nbins=30, labels={"x": "Prediction error (₹ lakh)"},
                               title=f"Error distribution · mean {np.mean(resid):+.2f} L")
            fig.update_traces(marker_color=TEAL)
            fig.add_vline(x=0, line_dash="dot", line_color="#0F172A")
            lo, hi = bundle["interval"]
            fig.add_vrect(x0=lo, x1=hi, fillcolor=GREEN, opacity=.08, line_width=0,
                          annotation_text="80% of errors", annotation_position="top left")
            fig.update_layout(yaxis_title="Properties", bargap=.05)
            chart(fig, 330)
    with e:
        with st.container(border=True):
            cm = bundle["confusion"]
            fig = go.Figure(go.Heatmap(z=cm, x=list(SEGMENTS), y=list(SEGMENTS), colorscale="Teal",
                                       text=cm, texttemplate="<b>%{text}</b>", textfont=dict(size=18), showscale=False))
            fig.update_layout(title="Confusion matrix", xaxis_title="Predicted", yaxis_title="Actual",
                              yaxis_autorange="reversed")
            chart(fig, 330)
            st.caption(f"{int(np.trace(cm))} of {int(cm.sum())} test properties placed in the right segment; "
                       "no Budget home was mistaken for Premium or vice versa."
                       if cm[0][2] == 0 and cm[2][0] == 0 else
                       f"{int(np.trace(cm))} of {int(cm.sum())} test properties placed in the right segment.")

with tab_card:
    a, b = st.columns([1.3, 1], gap="large")
    with a:
        with st.container(border=True):
            section("Model card", "🪪")
            card = {
                "Version": meta.get("version", 1), "Trained at (UTC)": meta["trained_at"].replace("T", " "),
                "Training time": f"{meta['training_seconds']} s", "Rows": meta["rows"],
                "Data fingerprint": meta["data_sha256"], "scikit-learn": meta["sklearn_version"],
                "Price model": meta["best_regressor"], "Segment model": meta["best_classifier"],
                "Price unit": "Indian Rupees, lakh (1 lakh = ₹1,00,000)",
                "Preprocessing": "StandardScaler + OneHotEncoder (Pipeline)",
                "Validation": "80/20 split stratified by segment + 5-fold CV",
                "Price range": f"80% interval from test errors ({bundle['interval'][0]:+.1f} / {bundle['interval'][1]:+.1f} L)",
                "Intended use": "Quick fair-value estimates for buyers, sellers and agents",
                "Limitations": "Synthetic training data; not a certified valuation",
            }
            st.dataframe(pd.DataFrame({"Property": card.keys(), "Value": [str(v) for v in card.values()]}),
                         hide_index=True, width="stretch")
            st.download_button("Download metadata (JSON)", json.dumps(meta, indent=2), "model_metadata.json",
                               "application/json", icon=":material/download:")
    with b:
        with st.container(border=True):
            section("Retrain models", "🔁")
            st.caption("Retrains all candidate models on the current dataset, re-runs cross-validation, selects the "
                       "best models and saves them as a new version. Takes about 10 seconds.")
            if st.button("Retrain now", type="primary", icon=":material/model_training:", width="stretch"):
                with st.status("Retraining models...", expanded=True) as status:
                    st.write("Training 4 regressors and 3 classifiers with 5-fold cross-validation...")
                    new = train()
                    st.write(f"Best: {new['meta']['best_regressor']} (R² {new['meta']['r2']:.3f}), "
                             f"{new['meta']['best_classifier']} (accuracy {new['meta']['accuracy']:.1%})")
                    m = save_bundle(new)
                    reload_bundle()
                    status.update(label=f"Saved model version {m['version']}", state="complete")
                st.toast(f"Model v{m['version']} is live", icon="🚀")
footer()
