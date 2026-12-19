"""UI styling, KPI helpers, and Plotly dashboard charts for SmartDocs AI."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.config import CATEGORIES, CATEGORY_META


def inject_custom_css() -> None:
    """Inject modern blue-and-white SaaS styling into Streamlit."""
    st.markdown(
        """
        <style>
        /* Global font and page layout */
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
            font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
            color: #F8FAFC;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        section[data-testid="stSidebar"] .stRadio > label {
            color: #94A3B8 !important;
            font-weight: 600;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        /* Brand Header Banner */
        .brand-banner {
            background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 55%, #0EA5E9 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1.4rem;
            box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.25);
        }
        .brand-banner h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: -0.02em;
        }
        .brand-banner p {
            margin: 0.35rem 0 0 0;
            font-size: 0.94rem;
            color: #E0F2FE;
        }

        /* KPI Metric Cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #2563EB;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 18px rgba(37, 99, 235, 0.08);
        }
        .kpi-label {
            font-size: 0.80rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.85rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #2563EB;
            margin-top: 0.3rem;
            font-weight: 500;
        }

        /* Category Tile Cards */
        .cat-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
        }
        .cat-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0F172A;
        }
        .cat-desc {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.2rem;
        }
        .cat-count-badge {
            display: inline-block;
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            font-size: 0.78rem;
            font-weight: 700;
            margin-top: 0.45rem;
        }

        /* Result Spotlight Panel */
        .result-card {
            background: #FFFFFF;
            border: 1px solid #BFDBFE;
            border-left: 6px solid #2563EB;
            border-radius: 12px;
            padding: 1.2rem 1.4rem;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.08);
            margin-top: 0.75rem;
            margin-bottom: 1rem;
        }
        .result-card.review {
            border-color: #FDE68A;
            border-left-color: #F59E0B;
        }

        .keyword-pill {
            display: inline-block;
            background: #EFF6FF;
            color: #1E40AF;
            border: 1px solid #DBEAFE;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }

        /* Offline Privacy Badge */
        .privacy-pill {
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.35);
            color: #34D399 !important;
            border-radius: 8px;
            padding: 0.55rem 0.75rem;
            font-size: 0.78rem;
            margin-top: 0.75rem;
            line-height: 1.35;
        }

        /* Clean button polish */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
            border: none;
            border-radius: 8px;
            font-weight: 600;
            padding: 0.55rem 1.2rem;
        }
        .stDownloadButton > button {
            border-radius: 8px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str | int, subtitle: str = "", accent: str = "#2563EB") -> None:
    """Render a styled KPI metric card."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_category_bar_chart(category_counts: Dict[str, int]) -> go.Figure:
    """Create a clean horizontal bar chart showing document counts per category."""
    rows = [
        {
            "Category": f"{CATEGORY_META[cat]['icon']} {cat}",
            "RawCategory": cat,
            "Count": category_counts.get(cat, 0),
            "Color": CATEGORY_META[cat]["color"],
        }
        for cat in CATEGORIES
    ]
    df = pd.DataFrame(rows).sort_values("Count", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=df["Count"],
            y=df["Category"],
            orientation="h",
            marker=dict(color=df["Color"], line=dict(width=0)),
            text=df["Count"],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Documents: %{x}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Documents by Category",
        xaxis_title="Document Count",
        yaxis_title="",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=10, r=30, t=48, b=20),
        height=390,
        xaxis=dict(dtick=1 if max(df["Count"].max(), 1) <= 10 else None, gridcolor="#F1F5F9"),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A"),
    )
    return fig


def build_category_donut_chart(category_counts: Dict[str, int]) -> go.Figure:
    """Create a donut chart of non-empty categories (or placeholder state when empty)."""
    non_zero = [(cat, cnt) for cat, cnt in category_counts.items() if cnt > 0]
    if not non_zero:
        fig = go.Figure()
        fig.add_annotation(
            text="No classified documents yet.<br>Upload a document to populate this chart.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#64748B"),
        )
        fig.update_layout(
            title="Category Distribution",
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            height=390,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    labels = [cat for cat, _ in non_zero]
    values = [cnt for _, cnt in non_zero]
    colors = [CATEGORY_META[cat]["color"] for cat in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.52,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="label+percent",
                hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Category Distribution Share",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=10, r=10, t=48, b=20),
        height=390,
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A"),
    )
    return fig


def build_confidence_breakdown_chart(top_probabilities: List[tuple[str, float]]) -> go.Figure:
    """Plot calibrated probability distribution across top categories for a classified file."""
    top_items = top_probabilities[:6]
    labels = [cat for cat, _ in reversed(top_items)]
    probs = [round(p * 100, 2) for _, p in reversed(top_items)]
    colors = [CATEGORY_META.get(cat, {}).get("color", "#2563EB") for cat in labels]

    fig = go.Figure(
        go.Bar(
            x=probs,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{p:.1f}%" for p in probs],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Probability: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Calibrated Class Probability Distribution",
        xaxis_title="Probability (%)",
        xaxis=dict(range=[0, 112], gridcolor="#F1F5F9"),
        yaxis_title="",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=10, r=25, t=44, b=20),
        height=270,
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A"),
    )
    return fig


def build_confusion_matrix_chart(cm: List[List[int]], labels: List[str]) -> go.Figure:
    """Create an annotated confusion matrix heatmap from real test evaluation counts."""
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted Category", y="Actual Category", color="Samples"),
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
    )
    fig.update_layout(
        title="Confusion Matrix (Held-Out Test Split)",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=10, r=10, t=50, b=20),
        height=520,
        xaxis=dict(tickangle=-35),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A"),
    )
    return fig


def build_per_class_metrics_chart(report_dict: Dict[str, Dict[str, float]], labels: List[str]) -> go.Figure:
    """Build grouped bar chart of Precision, Recall, and F1-Score per category."""
    rows = []
    for label in labels:
        metrics = report_dict.get(label, {})
        rows.append(
            {
                "Category": label,
                "Precision": round(float(metrics.get("precision", 0.0)) * 100, 2),
                "Recall": round(float(metrics.get("recall", 0.0)) * 100, 2),
                "F1-Score": round(float(metrics.get("f1-score", 0.0)) * 100, 2),
            }
        )
    df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Precision (%)", x=df["Category"], y=df["Precision"], marker_color="#2563EB"))
    fig.add_trace(go.Bar(name="Recall (%)", x=df["Category"], y=df["Recall"], marker_color="#0EA5E9"))
    fig.add_trace(go.Bar(name="F1-Score (%)", x=df["Category"], y=df["F1-Score"], marker_color="#10B981"))

    fig.update_layout(
        title="Per-Category Precision, Recall & F1-Score (%)",
        barmode="group",
        yaxis=dict(range=[0, 108], title="Score (%)", gridcolor="#F1F5F9"),
        xaxis=dict(tickangle=-30),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=10, r=10, t=50, b=20),
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A"),
    )
    return fig
