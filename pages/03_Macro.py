"""
Live macro context — DXY, Silver, VIX, TLT vs gold.
"""

import warnings
from datetime import datetime, timedelta
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

BG          = "#0d0d0b"
CARD_BG     = "#141410"
CARD_BORDER = "#222218"
GOLD        = "#c8a96e"
GREEN       = "#44aa44"
RED         = "#ff4444"
BLUE        = "#4a9eff"

MACRO_CONFIG = {
    "DXY":    {"ticker": "DX-Y.NYB", "color": RED,   "desc": "Dollar Index — inverse correlation with gold (-0.38)"},
    "Silver": {"ticker": "SI=F",     "color": BLUE,  "desc": "Silver futures — strongest co-movement with gold (+0.77)"},
    "VIX":    {"ticker": "^VIX",     "color": "#aa44ff", "desc": "Volatility index — fear gauge"},
    "TLT":    {"ticker": "TLT",      "color": GREEN, "desc": "Long-term bonds — inverse rates proxy (+0.21)"},
}

with open(Path(__file__).parent.parent / "icons" / "trending-up.svg") as f:
    svg_content = f.read()
svg_content = svg_content.replace("currentColor", GOLD)

st.set_page_config(
    page_title="Macro",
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
    .macro-card {{
        background: {CARD_BG};
        border: 1px solid {CARD_BORDER};
        border-radius: 8px;
        padding: 16px;
        height: 110px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
    }}
    .macro-value {{
        font-family: 'DM Serif Display', serif;
        font-size: 1.6rem;
        line-height: 1;
    }}
    .macro-label {{
        font-size: 0.68rem;
        color: #666655;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin-top: 4px;
    }}
    .macro-desc {{
        font-size: 0.7rem;
        color: #444433;
        margin-top: 4px;
    }}
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=300)
def fetch_macro_data(days: int = 180):
    end   = datetime.today() + timedelta(days=1)
    start = datetime.today() - timedelta(days=days)

    gold = yf.download("GC=F", start=start, end=end, progress=False)
    if isinstance(gold.columns, pd.MultiIndex):
        gold.columns = gold.columns.get_level_values(0)

    macro = {}
    for name, cfg in MACRO_CONFIG.items():
        try:
            df = yf.download(cfg["ticker"], start=start, end=end, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            macro[name] = df["Close"]
        except Exception:
            pass

    return gold, pd.DataFrame(macro).ffill()

st.markdown("# Macro Context")
st.markdown(
    "<p style='color:#555544; font-size:0.9rem; margin-top:-12px'>"
    "Live macro assets · Correlations confirmed in EDA · Refreshes every 5 minutes"
    "</p>",
    unsafe_allow_html=True,
)

col_refresh, _ = st.columns([1, 4])
with col_refresh:
    if st.button("Refresh", type="primary"):
        st.cache_data.clear()

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

with st.spinner("Fetching macro data..."):
    gold, macro = fetch_macro_data(180)

# Macro cards
cols = st.columns(len(MACRO_CONFIG))
for i, (name, cfg) in enumerate(MACRO_CONFIG.items()):
    if name in macro.columns:
        curr  = float(macro[name].iloc[-1])
        prev  = float(macro[name].iloc[-2])
        chg   = (curr - prev) / prev * 100
        color = GREEN if chg >= 0 else RED
        with cols[i]:
            st.markdown(f"""
            <div class='macro-card' style='border-top: 4px solid {cfg["color"]}'>
                <div class='macro-value' style='color:{cfg["color"]}'>{curr:,.2f}</div>
                <div class='macro-label'>{name} <span style='color:{color}'>{chg:+.2f}%</span></div>
                <div class='macro-desc'>{cfg["desc"]}</div>
            </div>
            """, unsafe_allow_html=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("### Gold vs Macro — Last 6 Months (Normalised)")

# Normalise all series to 100 at start
gold_norm  = gold["Close"] / gold["Close"].iloc[0] * 100
macro_norm = macro / macro.iloc[0] * 100

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=gold_norm.index, y=gold_norm,
    mode="lines", name="Gold",
    line=dict(color=GOLD, width=2.5),
))

for name, cfg in MACRO_CONFIG.items():
    if name in macro_norm.columns:
        fig.add_trace(go.Scatter(
            x=macro_norm.index, y=macro_norm[name],
            mode="lines", name=name,
            line=dict(color=cfg["color"], width=1.5, dash="dash"),
            opacity=0.7,
        ))

fig.add_hline(y=100, line=dict(color="#333322", width=1))
fig.update_layout(
    template="plotly_dark",
    paper_bgcolor=BG, plot_bgcolor=BG,
    height=420, hovermode="x unified",
    legend=dict(orientation="h", font=dict(color="#666655", size=11),
                bgcolor="rgba(0,0,0,0)"),
    xaxis=dict(gridcolor=CARD_BG),
    yaxis=dict(gridcolor=CARD_BG, title="Indexed (base=100)"),
    margin=dict(t=0, b=0),
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("### Rolling 30-Day Correlation with Gold")

gold_ret   = np.log(gold["Close"]).diff()
corr_data  = {}

for name in MACRO_CONFIG:
    if name in macro.columns:
        macro_ret       = np.log(macro[name]).diff()
        corr_data[name] = gold_ret.rolling(30).corr(macro_ret)

if corr_data:
    fig2 = go.Figure()
    for name, corr_series in corr_data.items():
        fig2.add_trace(go.Scatter(
            x=corr_series.index, y=corr_series,
            mode="lines", name=name,
            line=dict(color=MACRO_CONFIG[name]["color"], width=1.5),
        ))
    fig2.add_hline(y=0,    line=dict(color="#333322", width=1))
    fig2.add_hline(y=0.5,  line=dict(color="#333322", dash="dot", width=1))
    fig2.add_hline(y=-0.5, line=dict(color="#333322", dash="dot", width=1))
    fig2.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG, plot_bgcolor=BG,
        height=320, hovermode="x unified",
        legend=dict(orientation="h", font=dict(color="#666655", size=11),
                    bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor=CARD_BG),
        yaxis=dict(gridcolor=CARD_BG, title="Correlation", range=[-1, 1]),
        margin=dict(t=0, b=0),
    )
    st.plotly_chart(fig2, use_container_width=True)

st.markdown(
    "<p style='color:#333322; font-size:0.75rem; margin-top:8px'>"
    "Correlations computed on daily log-returns, 30-day rolling window. "
    "EDA confirmed: Silver +0.77, DXY -0.38, TLT +0.21. "
    "Data from yfinance, refreshes every 5 minutes."
    "</p>",
    unsafe_allow_html=True,
)
