"""
Simple long/short backtest — model signal vs buy-and-hold.
"""

import pickle
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BG          = "#0d0d0b"
CARD_BG     = "#141410"
CARD_BORDER = "#222218"
GOLD        = "#c8a96e"
GREEN       = "#44aa44"
RED         = "#ff4444"
BLUE        = "#4a9eff"

with open(Path(__file__).parent.parent / "icons" / "trending-up.svg") as f:
    svg_content = f.read()
svg_content = svg_content.replace("currentColor", GOLD)

st.set_page_config(
    page_title="Backtest",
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
    .stat-card {{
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
    .stat-value {{
        font-family: 'DM Serif Display', serif;
        font-size: 1.8rem;
        line-height: 1;
        letter-spacing: -0.02em;
    }}
    .stat-label {{
        font-size: 0.68rem;
        color: #666655;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin-top: 6px;
    }}
    div[data-testid="stSlider"] label {{
        color: #666655 !important;
        font-size: 0.75rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.1em !important;
    }}
</style>
""", unsafe_allow_html=True)

BASE = Path(__file__).parent.parent

@st.cache_data
def load_test_results():
    return pd.read_csv(
        BASE / "models" / "test_results.csv",
        parse_dates=["date"], index_col="date"
    )

st.markdown("# Backtest")
st.markdown(
    "<p style='color:#555544; font-size:0.9rem; margin-top:-12px'>"
    "Simple directional strategy — model signal vs buy-and-hold · Test period Feb–Mar 2026"
    "</p>",
    unsafe_allow_html=True,
)
st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

try:
    results = load_test_results()
except FileNotFoundError:
    st.error("Run the modelling notebook to generate test_results.csv")
    st.stop()



# Compute returns
results = results.copy()
results["actual_return"]    = results["actual"].pct_change().fillna(0)
results["pred_return"]      = results["pred_log_return"].fillna(0)

# Strategy — long if predicted change > threshold, short if < -threshold, flat otherwise
results["signal"] = np.where(
    results["pred_return"] > 0,  1,
    np.where(
    results["pred_return"] < 0, -1, 0)
)

results["strategy_return"]  = results["signal"].shift(1).fillna(0) * results["actual_return"]
results["bah_cumret"]        = (1 + results["actual_return"]).cumprod() - 1
results["strategy_cumret"]  = (1 + results["strategy_return"]).cumprod() - 1

# Metrics
total_strat = float(results["strategy_cumret"].iloc[-1]) * 100
total_bah   = float(results["bah_cumret"].iloc[-1]) * 100
n_long      = int((results["signal"] == 1).sum())
n_short     = int((results["signal"] == -1).sum())
n_flat      = int((results["signal"] == 0).sum())
win_rate    = float(
    (results[results["signal"] != 0]["strategy_return"] > 0).mean() * 100
)

# Cards
c1, c2, c3, c4 = st.columns(4)
strat_color = GREEN if total_strat >= 0 else RED
bah_color   = GREEN if total_bah >= 0 else RED

for col, val, label, color in [
    (c1, f"{total_strat:+.2f}%",  "Strategy return",    strat_color),
    (c2, f"{total_bah:+.2f}%",    "Buy & hold return",  bah_color),
    (c3, f"{win_rate:.1f}%",      "Win rate",           BLUE),
    (c4, f"{n_long}L / {n_short}S", "Long / Short days", GOLD),
]:
    with col:
        st.markdown(f"""
        <div class='stat-card' style='border-top: 4px solid {color}'>
            <div class='stat-value' style='color:{color}'>{val}</div>
            <div class='stat-label'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("### Cumulative Return — Strategy vs Buy & Hold")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=results.index, y=results["strategy_cumret"] * 100,
    mode="lines", name="Strategy",
    line=dict(color=GOLD, width=2),
    fill="tozeroy",
    fillcolor="rgba(200,169,110,0.08)",
))
fig.add_trace(go.Scatter(
    x=results.index, y=results["bah_cumret"] * 100,
    mode="lines", name="Buy & Hold",
    line=dict(color=BLUE, width=2, dash="dash"),
))
fig.add_hline(y=0, line=dict(color="#333322", width=1))
fig.update_layout(
    template="plotly_dark",
    paper_bgcolor=BG, plot_bgcolor=BG,
    height=380, hovermode="x unified",
    legend=dict(orientation="h", font=dict(color="#666655", size=11),
                bgcolor="rgba(0,0,0,0)"),
    xaxis=dict(gridcolor=CARD_BG),
    yaxis=dict(gridcolor=CARD_BG, title="Cumulative Return (%)", ticksuffix="%"),
    margin=dict(t=0, b=0),
)
st.plotly_chart(fig, use_container_width=True)


st.markdown(
    "<p style='color:#555544; font-size:0.82rem; margin-top:8px'>"
    "The model is optimised for price prediction accuracy (RMSE), not for trading signals. "
    "A low RMSE does not imply directional accuracy — the model can predict $4,900 "
    "when actual is $4,800 (small error) while getting the direction wrong. <br>"
    "A dedicated directional model would require different training objectives."
    "</p>",
    unsafe_allow_html=True,
)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("### Daily Signals")

signal_colors = {1: GREEN, -1: RED, 0: "#444433"}
signal_labels = {1: "Long", -1: "Short", 0: "Flat"}

fig2 = go.Figure()
fig2.add_trace(go.Bar(
    x=results.index,
    y=results["strategy_return"] * 100,
    marker_color=[signal_colors[s] for s in results["signal"].shift(1).fillna(0).astype(int)],
    opacity=0.85,
    name="Daily P&L",
))
fig2.add_hline(y=0, line=dict(color="#333322", width=1))
fig2.update_layout(
    template="plotly_dark",
    paper_bgcolor=BG, plot_bgcolor=BG,
    height=280, hovermode="x unified",
    xaxis=dict(gridcolor=CARD_BG),
    yaxis=dict(gridcolor=CARD_BG, title="Daily Return (%)", ticksuffix="%"),
    margin=dict(t=0, b=0),
    showlegend=False,
)
st.plotly_chart(fig2, use_container_width=True)

st.markdown(
    "<p style='color:#333322; font-size:0.75rem; margin-top:8px'>"
    "Simplified backtest — no transaction costs, slippage, or position sizing. "
    "Signal generated from predicted log-return. Not financial advice."
    "</p>",
    unsafe_allow_html=True,
)
