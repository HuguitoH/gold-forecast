"""
Gold Price Forecasting — Live Dashboard
Main page: real-time gold price + next-day prediction.
"""

import pickle
import warnings
from datetime import datetime, timedelta
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from src.features import build_features
from src.forecast import walk_forward_predict

BG          = "#0d0d0b"
CARD_BG     = "#141410"
CARD_BORDER = "#222218"
GOLD        = "#c8a96e"
GREEN       = "#44aa44"
RED         = "#ff4444"
BLUE        = "#4a9eff"

with open(Path(__file__).parent / "icons" / "trending-up.svg") as f:
    svg_content = f.read()
svg_content = svg_content.replace("currentColor", GREEN)

st.set_page_config(
    page_title="Gold Forecast",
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
    .price-card {{
        background: {CARD_BG};
        border: 1px solid {CARD_BORDER};
        border-radius: 8px;
        padding: 24px;
        text-align: center;
        height: 150px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
    }}
    .price-value {{
        font-family: 'DM Serif Display', serif;
        font-size: 2.4rem;
        line-height: 1;
        letter-spacing: -0.02em;
    }}
    .price-label {{
        font-size: 0.68rem;
        color: #666655;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin-top: 6px;
    }}
    .price-sub {{ font-size: 0.85rem; margin-top: 6px; }}
    .signal-badge {{
        display: inline-block;
        padding: 4px 14px;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-top: 8px;
    }}
    .signal-up   {{ background: rgba(68,170,68,0.15);  color: {GREEN}; }}
    .signal-down {{ background: rgba(255,68,68,0.15);  color: {RED}; }}
    .signal-flat {{ background: rgba(74,158,255,0.15); color: {BLUE}; }}
    div[data-testid="stSelectbox"] label {{
        color: #666655 !important;
        font-size: 0.75rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.1em !important;
    }}
</style>
""", unsafe_allow_html=True)

BASE = Path(__file__).parent

MACRO_TICKERS = {
    "DXY":    "DX-Y.NYB",
    "Silver": "SI=F",
    "VIX":    "^VIX",
    "TLT":    "TLT",
}

@st.cache_resource
def load_bundle():
    with open(BASE / "models" / "xgb_bundle.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data(ttl=300)
def fetch_live_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch latest gold and macro data. Cached for 5 minutes."""
    end   = datetime.today() + timedelta(days=1)
    start = datetime.today() - timedelta(days=400)

    gold = yf.download("GC=F", start=start, end=end, progress=False)
    if isinstance(gold.columns, pd.MultiIndex):
        gold.columns = gold.columns.get_level_values(0)
    gold.index = pd.to_datetime(gold.index)

    macro_frames = {}
    for name, ticker in MACRO_TICKERS.items():
        try:
            df = yf.download(ticker, start=start, end=end, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            macro_frames[name] = df["Close"]
        except Exception:
            pass

    macro = pd.DataFrame(macro_frames).ffill()
    return gold, macro

def predict_next_day(gold: pd.DataFrame, macro: pd.DataFrame, bundle: dict) -> dict:
    """Build features from latest data and predict next day's close."""
    df_feat = build_features(gold, macro)
    df_feat = df_feat.dropna()

    feature_cols = bundle["feature_cols"]
    model        = bundle["model"]

    last_row     = df_feat.iloc[[-1]][feature_cols]
    last_row     = last_row.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

    pred_log_r   = float(model.predict(last_row)[0])
    last_close   = float(gold["Close"].iloc[-1])
    pred_price   = last_close * np.exp(pred_log_r)
    pred_change  = (pred_price - last_close) / last_close * 100

    return {
        "last_close":   last_close,
        "pred_price":   pred_price,
        "pred_change":  pred_change,
        "pred_log_ret": pred_log_r,
        "last_date":    gold.index[-1],
    }

def signal(change_pct: float) -> tuple[str, str]:
    if change_pct > 0.2:
        return "Bullish", "up"
    elif change_pct < -0.2:
        return "Bearish", "down"
    else:
        return "Neutral", "flat"

bundle = load_bundle()

# Header
st.markdown("# Gold Price Forecast")
st.markdown(
    f"<p style='color:#555544; font-size:0.9rem; margin-top:-12px'>"
    f"XAU/USD · Live data via yfinance · XGBoost walk-forward · "
    f"Test RMSE ${bundle['metrics']['rmse']:.0f} · R²={bundle['metrics']['r2']:.2f}"
    f"</p>",
    unsafe_allow_html=True,
)

col_refresh, _ = st.columns([1, 4])
with col_refresh:
    if st.button("Refresh Data", type="primary"):
        st.cache_data.clear()

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# Fetch data
with st.spinner("Fetching live data..."):
    gold, macro = fetch_live_data()
    prediction  = predict_next_day(gold, macro, bundle)

last_close  = prediction["last_close"]
pred_price  = prediction["pred_price"]
pred_change = prediction["pred_change"]
last_date   = prediction["last_date"]
sig_label, sig_cls = signal(pred_change)

# 1-day actual change
prev_close   = float(gold["Close"].iloc[-2]) if len(gold) > 1 else last_close
actual_change = (last_close - prev_close) / prev_close * 100
ac_color      = GREEN if actual_change >= 0 else RED
pc_color      = GREEN if pred_change >= 0 else RED

# Status cards
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class='price-card' style='border-top: 4px solid {GOLD}'>
        <div class='price-value' style='color:{GOLD}'>${last_close:,.2f}</div>
        <div class='price-label'>Current price · {last_date.strftime('%b %d %Y')}</div>
        <div class='price-sub' style='color:{ac_color}'>{actual_change:+.2f}% today</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class='price-card' style='border-top: 4px solid {pc_color}'>
        <div class='price-value' style='color:{pc_color}'>${pred_price:,.2f}</div>
        <div class='price-label'>Next day prediction</div>
        <div class='signal-badge signal-{sig_cls}'>{sig_label} {pred_change:+.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class='price-card' style='border-top: 4px solid {BLUE}'>
        <div class='price-value' style='color:{BLUE}'>${bundle['metrics']['rmse']:.0f}</div>
        <div class='price-label'>Model RMSE (test)</div>
        <div class='price-sub' style='color:#666655'>R²={bundle['metrics']['r2']:.4f}</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class='price-card' style='border-top: 4px solid {GREEN}'>
        <div class='price-value' style='color:{GREEN}'>{bundle['metrics']['accuracy']:.1f}%</div>
        <div class='price-label'>Model accuracy</div>
        <div class='price-sub' style='color:#666655'>MAPE {bundle['metrics']['mape']:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("### Price History & Next-Day Prediction")

# Chart — last 90 days + prediction
hist_start = gold.index[-1] - pd.DateOffset(days=90)
gold_plot  = gold[gold.index >= hist_start]

next_date = pd.Timestamp(last_date) + pd.offsets.BDay(1)

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=gold_plot.index, y=gold_plot["Close"],
    mode="lines", name="Historical",
    line=dict(color=BLUE, width=2),
))

fig.add_trace(go.Scatter(
    x=[last_date, next_date],
    y=[last_close, pred_price],
    mode="lines+markers",
    name="Prediction",
    line=dict(color=pc_color, width=2, dash="dash"),
    marker=dict(
        size=[6, 12],
        color=[BLUE, pc_color],
        symbol=["circle", "diamond"],
        line=dict(color=BG, width=1),
    ),
))

fig.add_hline(
    y=pred_price,
    line=dict(color=pc_color, dash="dot", width=1),
    annotation_text=f"Prediction  ${pred_price:,.2f}",
    annotation_font=dict(color=pc_color, size=10),
    annotation_position="right",
)

fig.add_vline(
    x=last_date.timestamp() * 1000,
    line=dict(color="#333322", dash="dash", width=1),
    annotation_text="Today",
    annotation_font=dict(color="#555544", size=10),
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor=BG, plot_bgcolor=BG,
    height=420, hovermode="x unified",
    legend=dict(orientation="h", font=dict(color="#666655", size=11),
                bgcolor="rgba(0,0,0,0)"),
    xaxis=dict(gridcolor=CARD_BG),
    yaxis=dict(gridcolor=CARD_BG, title="Price (USD)", tickformat="$,.0f"),
    margin=dict(t=16, b=0, r=120),
)

st.plotly_chart(fig, use_container_width=True)

# Macro snapshot
st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("### Macro Snapshot")

macro_cols = st.columns(len(MACRO_TICKERS))
for i, (name, _) in enumerate(MACRO_TICKERS.items()):
    if name in macro.columns:
        curr = float(macro[name].iloc[-1])
        prev = float(macro[name].iloc[-2]) if len(macro) > 1 else curr
        chg  = (curr - prev) / prev * 100
        color = GREEN if chg >= 0 else RED
        with macro_cols[i]:
            st.markdown(f"""
            <div class='price-card' style='border-top: 4px solid {BLUE}; height:120px'>
                <div class='price-value' style='color:#e8e3d9; font-size:1.6rem'>{curr:,.2f}</div>
                <div class='price-label'>{name}</div>
                <div class='price-sub' style='color:{color}'>{chg:+.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

st.markdown(
    f"<p style='color:#333322; font-size:0.75rem; margin-top:24px'>"
    f"Data refreshes every 5 minutes. XGBoost trained on GC=F 2015–2026. "
    f"Prediction uses last available OHLCV + macro data. "
    f"Not financial advice."
    f"</p>",
    unsafe_allow_html=True,
)
