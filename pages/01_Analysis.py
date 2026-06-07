"""
Model performance analysis — test period forecast vs actual + SHAP importance.
"""

import pickle
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

from src.features import build_features
from src.forecast import walk_forward_predict, sanitize
from src.evaluate import compute_metrics

BG          = "#0d0d0b"
CARD_BG     = "#141410"
CARD_BORDER = "#222218"
GOLD        = "#c8a96e"
GREEN       = "#44aa44"
RED         = "#ff4444"
BLUE        = "#4a9eff"

MACRO_TICKERS = {"DXY": "DX-Y.NYB", "Silver": "SI=F", "VIX": "^VIX", "TLT": "TLT"}

with open(Path(__file__).parent.parent / "icons" / "chart-line.svg") as f:
    svg_content = f.read()
svg_content = svg_content.replace("currentColor", GOLD)

st.set_page_config(
    page_title="Model Analysis",
    page_icon=svg_content,
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@300;400;500&display=swap');
    html, body, [class*="css"] {{ font-family: 'DM Mono', monospace; }}
    h1, h2, h3, h4 {{ font-family: 'DM Serif Display', serif !important; letter-spacing: -0.02em; }}
    .stApp {{ background-color: {BG}; color: #e8e3d9; }}
    .section-divider {{ border: none; border-top: 1px solid {CARD_BORDER}; margin: 24px 0; }}
    .metric-card {{
        background: {CARD_BG};
        border: 1px solid {CARD_BORDER};
        border-radius: 8px;
        padding: 20px;
        text-align: center;
        height: 120px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }}
    .metric-value {{
        font-family: 'DM Serif Display', serif;
        font-size: 1.8rem;
        line-height: 1;
        letter-spacing: -0.02em;
    }}
    .metric-label {{
        font-size: 0.68rem;
        color: #666655;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin-top: 6px;
    }}
</style>
""", unsafe_allow_html=True)

BASE = Path(__file__).parent.parent

@st.cache_resource
def load_bundle():
    with open(BASE / "models" / "xgb_bundle.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_test_results():
    return pd.read_csv(BASE / "models" / "test_results.csv", parse_dates=["date"], index_col="date")

@st.cache_data
def load_comparison():
    return pd.read_csv(BASE / "models" / "model_comparison.csv")

bundle     = load_bundle()
comparison = load_comparison()

st.markdown("# Model Analysis")
st.markdown(
    "<p style='color:#555544; font-size:0.9rem; margin-top:-12px'>"
    "XGBoost walk-forward · Test period Feb–Mar 2026 · 28 EDA-justified features"
    "</p>",
    unsafe_allow_html=True,
)
st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# Metrics cards
c1, c2, c3, c4 = st.columns(4)
for col, val, label, color in [
    (c1, f"${bundle['metrics']['rmse']:.2f}",     "RMSE",     GOLD),
    (c2, f"${bundle['metrics']['mae']:.2f}",      "MAE",      BLUE),
    (c3, f"{bundle['metrics']['r2']:.4f}",        "R²",       BLUE),
    (c4, f"{bundle['metrics']['accuracy']:.1f}%", "Accuracy", GREEN),
]:
    with col:
        st.markdown(f"""
        <div class='metric-card' style='border-top: 4px solid {color}'>
            <div class='metric-value' style='color:{color}'>{val}</div>
            <div class='metric-label'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# Comparison table
st.markdown("### Model Comparison")
st.dataframe(
    comparison.sort_values("rmse")[["model", "rmse", "mae", "mape", "r2", "accuracy"]],
    use_container_width=True,
    hide_index=True,
    column_config={
        "model":    st.column_config.TextColumn("Model"),
        "rmse":     st.column_config.NumberColumn("RMSE ($)",    format="%.2f"),
        "mae":      st.column_config.NumberColumn("MAE ($)",     format="%.2f"),
        "mape":     st.column_config.NumberColumn("MAPE (%)",    format="%.2f"),
        "r2":       st.column_config.NumberColumn("R²",          format="%.4f"),
        "accuracy": st.column_config.NumberColumn("Accuracy (%)", format="%.2f"),
    }
)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("### Forecast vs Actual — Test Period")

try:
    test_results = load_test_results()

    errors = test_results["actual"] - test_results["predicted"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=test_results.index, y=test_results["actual"],
        mode="lines", name="Actual",
        line=dict(color="#ffffff", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=test_results.index, y=test_results["predicted"],
        mode="lines", name="XGBoost",
        line=dict(color=GOLD, width=2, dash="dash"),
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG, plot_bgcolor=BG,
        height=380, hovermode="x unified",
        legend=dict(orientation="h", font=dict(color="#666655", size=11),
                    bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor=CARD_BG),
        yaxis=dict(gridcolor=CARD_BG, title="Price (USD)", tickformat="$,.0f"),
        margin=dict(t=0, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Error distribution
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("### Error Distribution")

    fig2 = go.Figure(go.Histogram(
        x=errors, nbinsx=20,
        marker_color=GOLD, opacity=0.85,
    ))
    fig2.add_vline(x=0,            line=dict(color="#666", width=1))
    fig2.add_vline(x=errors.mean(), line=dict(color=RED, dash="dash", width=1.5),
                   annotation_text=f"Mean {errors.mean():+.1f}",
                   annotation_font=dict(color=RED, size=10))
    fig2.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG, plot_bgcolor=BG,
        height=280, xaxis_title="Error (USD)",
        margin=dict(t=0, b=0),
    )
    st.plotly_chart(fig2, use_container_width=True)

except FileNotFoundError:
    st.info("Run the modelling notebook to generate test_results.csv")

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("### SHAP Feature Importance")

shap_importance = pd.Series(bundle["shap_importance"]).sort_values(ascending=True).tail(15)

fig3 = go.Figure(go.Bar(
    x=shap_importance.values,
    y=shap_importance.index,
    orientation="h",
    marker_color=GOLD,
    opacity=0.85,
    text=[f"{v:.5f}" for v in shap_importance.values],
    textposition="outside",
    textfont=dict(color="#666655", size=10),
))
fig3.update_layout(
    template="plotly_dark",
    paper_bgcolor=BG, plot_bgcolor=BG,
    height=460,
    margin=dict(l=0, r=80, t=0, b=0),
    xaxis=dict(gridcolor=CARD_BG, showticklabels=False),
    yaxis=dict(gridcolor="rgba(0,0,0,0)"),
)
st.plotly_chart(fig3, use_container_width=True)

st.markdown(
    "<p style='color:#333322; font-size:0.75rem'>"
    "atr_rel and vol_realized dominate — volatility regime is the strongest predictor. "
    "silver_ret_lag1 and dxy_ret_lag1 confirm EDA correlation findings. "
    "XGBoost trained on GC=F 2015–2026, walk-forward refit daily."
    "</p>",
    unsafe_allow_html=True,
)
