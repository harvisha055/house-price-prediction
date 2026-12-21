"""Per-property PDF valuation report (ReportLab).

Note: the built-in PDF fonts have no rupee glyph, so prices are written as "Rs." in the PDF.
"""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import APP_NAME
from .config import FEATURE_SPEC, FEATURES, LABELS

TEAL = colors.HexColor("#0D9488")
NAVY = colors.HexColor("#0F2A44")
GREEN = colors.HexColor("#10B981")
RED = colors.HexColor("#EF4444")
BLUE = colors.HexColor("#3B82F6")
GREY = colors.HexColor("#6B7280")
DEAL_COLOR = {"Good deal": GREEN, "Fair price": BLUE, "Overpriced": RED}


def lakh(x: float) -> str:
    x = float(x)
    return f"Rs. {x / 100:.2f} Cr" if x >= 100 else f"Rs. {x:.1f} L"


def _fmt(name: str, value) -> str:
    spec = FEATURE_SPEC[name]
    if hasattr(spec, "unit"):
        return f"{float(value):g}{(' ' + spec.unit) if spec.unit else ''}"
    return str(value)


def _contribution_chart(contrib: pd.Series, width: float = 16 * cm) -> Drawing:
    top = contrib.head(8)
    row_h, label_w = 18, 150
    height = row_h * len(top) + 20
    d = Drawing(width, height)
    max_abs = max(float(top.abs().max()), 0.5)
    plot_w = width - label_w - 90
    zero_x = label_w + 45 + plot_w / 2
    d.add(Line(zero_x, 0, zero_x, height - 10, strokeColor=GREY, strokeWidth=0.5))
    for i, (name, v) in enumerate(top.items()):
        y = height - 20 - i * row_h
        bar_w = (abs(v) / max_abs) * (plot_w / 2)
        x = zero_x if v >= 0 else zero_x - bar_w
        d.add(Rect(x, y, bar_w, row_h - 6, fillColor=GREEN if v >= 0 else RED, strokeColor=None))
        d.add(String(label_w - 6, y + 3, LABELS[name], fontSize=8, textAnchor="end", fillColor=colors.black))
        tx = zero_x + bar_w + 4 if v >= 0 else zero_x - bar_w - 4
        d.add(String(tx, y + 3, f"{v:+.1f} L", fontSize=8, textAnchor="start" if v >= 0 else "end", fillColor=GREY))
    return d


def property_report(title: str, code: str, features: dict, result: dict, contrib: pd.Series,
                    boosters: pd.DataFrame, improved: dict, model_meta: dict,
                    asking: float | None = None, deal: str | None = None) -> bytes:
    """Build a one-to-two page PDF valuation report and return it as bytes."""
    buf = io.BytesIO()
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=NAVY, fontSize=20, alignment=0, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=TEAL, fontSize=12.5, spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=GREY)
    W = A4[0] - 4 * cm

    story = [Paragraph(f"{APP_NAME} · Property Valuation Report", h1),
             Paragraph(f"Generated {datetime.now():%d %b %Y, %H:%M} · model v{model_meta.get('version', '-')} "
                       f"({model_meta.get('best_regressor')}, {model_meta.get('best_classifier')})", small),
             Spacer(1, 10)]

    summary = Table([
        ["Property", "ID", "Fair value", "Likely range", "Per sq ft", "Segment", "Asking / deal"],
        [Paragraph(f"<b>{title}</b>", body), code, lakh(result["predicted_price"]),
         f"{result['price_low']:.0f} - {result['price_high']:.0f} L", f"Rs. {result['price_per_sqft']:,.0f}",
         result["predicted_segment"], f"{lakh(asking)} · {deal}" if asking else "not given"],
    ], colWidths=[3.6 * cm, 1.9 * cm, 2.2 * cm, 2.3 * cm, 2.1 * cm, 1.9 * cm, W - 14.0 * cm])
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("FONTNAME", (1, 1), (-1, 1), "Helvetica-Bold"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if deal:
        style.append(("TEXTCOLOR", (6, 1), (6, 1), DEAL_COLOR[deal]))
    summary.setStyle(TableStyle(style))
    story += [summary, Spacer(1, 6),
              Paragraph("Fair value is the model's estimate of the market price. The likely range covers 80% of "
                        "the model's errors on unseen test properties. Deal: Good deal = asking price at least 10% "
                        "below fair value, Overpriced = at least 10% above, otherwise Fair price. "
                        "1 Cr (crore) = 100 L (lakh) = Rs. 1,00,00,000.", small)]

    story.append(Paragraph("Property details", h2))
    rows = [["Feature", "Value", "Feature", "Value"]]
    pairs = [(LABELS[f], _fmt(f, features[f])) for f in FEATURES]
    for i in range(0, len(pairs), 2):
        a = pairs[i]
        b = pairs[i + 1] if i + 1 < len(pairs) else ("", "")
        rows.append([a[0], a[1], b[0], b[1]])
    prof = Table(rows, colWidths=[4.5 * cm, 3.5 * cm, 4.5 * cm, W - 12.5 * cm])
    prof.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F0FDFA")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#E5E7EB")),
    ]))
    story.append(prof)

    story.append(Paragraph("What drives this price?", h2))
    story.append(Paragraph("Lakh each feature adds (green) or removes (red) compared with an average property "
                           "in the dataset.", small))
    story += [Spacer(1, 4), _contribution_chart(contrib, W)]

    story.append(Paragraph("Value boosters before selling", h2))
    if boosters.empty:
        story.append(Paragraph("No simple upgrades apply: the property already has the main value-adding features.",
                               body))
    else:
        rows = [["#", "Upgrade", "Value added", "Est. cost", "Net gain"]]
        for i, r in boosters.iterrows():
            rows.append([str(i + 1), r["action"], f"+{r['value_gain']:.1f} L", f"{r['cost']:.1f} L",
                         f"{r['net_gain']:+.1f} L"])
        t = Table(rows, colWidths=[0.8 * cm, 7.6 * cm, 2.8 * cm, 2.6 * cm, W - 13.8 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), TEAL), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F0FDFA")]),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#E5E7EB")),
        ]))
        story += [t, Spacer(1, 6),
                  Paragraph(f"<b>If all profitable upgrades are made:</b> fair value {lakh(improved['predicted_price'])} "
                            f"({improved['predicted_segment']} segment).", body)]

    story += [Spacer(1, 14), Paragraph(
        "This report is produced by a machine-learning model trained on a synthetic dataset for educational "
        "purposes. Valuations are estimates and do not replace a professional property valuation.", small)]

    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm,
                      bottomMargin=1.6 * cm, title=f"Valuation {code}").build(story)
    return buf.getvalue()
