"""Dengue Admissions Forecaster - Streamlit app with a neumorphic (soft UI) design.
Run:  streamlit run app/app.py
"""
import base64
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from common import DAILY_CSV, MODEL_DIR, build_model, forecast, valid_origins

st.set_page_config(page_title="Dengue Forecaster", page_icon="🦟", layout="wide",
                   initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ palette
BG, LIGHT, DARK = "#e0e5ec", "#ffffff", "#a3b1c6"
TEXT, MUTED, GRID = "#3d4468", "#7b819e", "#c9d1de"
ACCENT, TEAL, AMBER, RED = "#6d5dfc", "#1fb5a3", "#f2a33a", "#e5484d"

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, input, label { font-family: 'Poppins','Segoe UI',sans-serif !important; }
.stApp { background: %BG% !important; color: %TEXT%; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; }

.neu { background:%BG%; border-radius:26px; padding:22px 26px; margin-bottom:22px;
       box-shadow: 9px 9px 18px %DARK%, -9px -9px 18px %LIGHT%; }
.neu-in { background:%BG%; border-radius:18px;
          box-shadow: inset 5px 5px 10px %DARK%, inset -5px -5px 10px %LIGHT%; }

.hero { display:flex; align-items:center; gap:24px; flex-wrap:wrap; }
.hero .icon { width:84px; height:84px; border-radius:50%; display:flex; align-items:center; justify-content:center;
              font-size:40px; background:%BG%; box-shadow: 7px 7px 14px %DARK%, -7px -7px 14px %LIGHT%; }
.hero h1 { margin:0; font-size:30px; font-weight:700; color:%TEXT%; line-height:1.15; }
.hero p { margin:6px 0 10px 0; color:%MUTED%; font-size:14px; }
.chip { display:inline-block; margin:4px 8px 0 0; padding:6px 14px; border-radius:999px; font-size:12px; font-weight:600;
        color:%MUTED%; background:%BG%; box-shadow: inset 3px 3px 6px %DARK%, inset -3px -3px 6px %LIGHT%; }

.kpi { background:%BG%; border-radius:22px; padding:18px 20px; height:100%;
       box-shadow: 7px 7px 14px %DARK%, -7px -7px 14px %LIGHT%; }
.kpi .lab { font-size:11px; letter-spacing:.09em; text-transform:uppercase; color:%MUTED%; font-weight:600; }
.kpi .val { font-size:34px; font-weight:700; color:%TEXT%; line-height:1.2; margin-top:4px; }
.kpi .sub { font-size:12px; color:%MUTED%; margin-top:2px; }
.kpi .accent { color:%ACCENT%; }

.status { display:flex; align-items:center; gap:18px; flex-wrap:wrap; }
.dot { width:46px; height:46px; border-radius:50%; display:flex; align-items:center; justify-content:center;
       font-size:20px; font-weight:700; color:#fff; box-shadow: 4px 4px 8px %DARK%, -4px -4px 8px %LIGHT%; }
.status h3 { margin:0; font-size:18px; color:%TEXT%; }
.status p { margin:2px 0 0 0; font-size:13px; color:%MUTED%; }

.sect { font-size:13px; font-weight:700; letter-spacing:.09em; text-transform:uppercase; color:%MUTED%; margin:0 0 14px 4px; }

.tbl { width:100%; border-collapse:separate; border-spacing:0 10px; }
.tbl th { text-align:left; font-size:11px; letter-spacing:.08em; text-transform:uppercase; color:%MUTED%; padding:0 14px; font-weight:600; }
.tbl td { padding:11px 14px; font-size:14px; color:%TEXT%; background:%BG%; }
.tbl tr td:first-child { border-radius:14px 0 0 14px; box-shadow: inset 3px 3px 6px %DARK%, inset -3px -3px 6px %LIGHT%; font-weight:600; }
.tbl tr td:last-child { border-radius:0 14px 14px 0; }
.track { height:10px; border-radius:6px; background:%BG%; min-width:120px;
         box-shadow: inset 2px 2px 4px %DARK%, inset -2px -2px 4px %LIGHT%; }
.fill { height:10px; border-radius:6px; background: linear-gradient(90deg, %TEAL%, %ACCENT%); }

.kv { display:flex; justify-content:space-between; padding:10px 4px; font-size:14px; border-bottom:1px solid %GRID%; }
.kv:last-child { border-bottom:none; }
.kv span:first-child { color:%MUTED%; } .kv span:last-child { color:%TEXT%; font-weight:600; }
.note { font-size:13px; color:%MUTED%; line-height:1.7; }
.note b { color:%TEXT%; }
.foot { text-align:center; font-size:12px; color:%MUTED%; margin-top:8px; line-height:1.8; }

div[data-baseweb="select"] > div { background:%BG% !important; border:none !important; border-radius:16px !important;
    min-height:48px; box-shadow: inset 5px 5px 10px %DARK%, inset -5px -5px 10px %LIGHT% !important; }
div[data-baseweb="select"] span, div[data-baseweb="select"] div, div[data-baseweb="select"] svg { color:%TEXT% !important; fill:%TEXT% !important; }
div[data-baseweb="popover"] > div, ul[role="listbox"] { background:%BG% !important; border-radius:14px !important; }
li[role="option"] { color:%TEXT% !important; background:%BG% !important; }
li[role="option"]:hover { background:#d3dae5 !important; }
[data-testid="stWidgetLabel"] p, label p { color:%MUTED% !important; font-weight:600; font-size:12px !important;
    letter-spacing:.08em; text-transform:uppercase; }

div[data-baseweb="tab-list"] { gap:14px; background:transparent !important; padding:6px 4px 14px 4px; }
button[data-baseweb="tab"] { background:%BG% !important; border-radius:16px !important; padding:10px 24px !important; height:auto !important;
    box-shadow: 5px 5px 10px %DARK%, -5px -5px 10px %LIGHT%; color:%MUTED% !important; font-weight:600 !important; }
button[data-baseweb="tab"][aria-selected="true"] { box-shadow: inset 4px 4px 8px %DARK%, inset -4px -4px 8px %LIGHT%;
    color:%ACCENT% !important; }
button[data-baseweb="tab"] p { font-weight:600 !important; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display:none !important; }

.stDownloadButton > button { background:%BG% !important; color:%ACCENT% !important; border:none !important; border-radius:16px !important;
    padding:10px 24px !important; font-weight:600 !important; box-shadow: 6px 6px 12px %DARK%, -6px -6px 12px %LIGHT% !important; }
.stDownloadButton > button:hover { box-shadow: inset 4px 4px 8px %DARK%, inset -4px -4px 8px %LIGHT% !important; }
"""
for k, v in {"BG": BG, "LIGHT": LIGHT, "DARK": DARK, "TEXT": TEXT, "MUTED": MUTED, "GRID": GRID,
             "ACCENT": ACCENT, "TEAL": TEAL}.items():
    CSS = CSS.replace(f"%{k}%", v)
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def html(s):
    """Render an HTML snippet (lines are joined so Markdown never treats it as a code block)."""
    st.markdown("".join(line.strip() for line in s.strip().splitlines()), unsafe_allow_html=True)


def img_tag(fig, alt):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<img alt="{alt}" style="width:100%;border-radius:14px;" src="data:image/png;base64,{b64}"/>'


def style_axis(ax):
    ax.set_facecolor(BG)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8, alpha=0.8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


def forecast_chart(hist, dates, pred, actual_future, origin, band):
    fig, ax = plt.subplots(figsize=(10, 4.1), facecolor=BG)
    style_axis(ax)
    ax.plot(hist.index, hist.values, color=ACCENT, lw=2.4, label="Reported admissions (last 30 days)")
    xs = [hist.index[-1]] + list(dates)
    ys = [hist.iloc[-1]] + list(pred)
    ax.plot(xs, ys, color=TEAL, lw=2.4, ls="--", marker="o", ms=5, label="7-day forecast")
    if band is not None:
        ax.fill_between(dates, np.clip(pred - band, 0, None), pred + band, color=TEAL, alpha=0.16, lw=0,
                        label="forecast ± typical test error (MAE)")
    if actual_future.notna().any():
        ax.scatter(actual_future.index[actual_future.notna()], actual_future.dropna().values, color=TEXT, s=26,
                   zorder=5, label="actual (next 7 days)")
    ax.axvline(origin, color=MUTED, lw=1, ls=":")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left")
    fig.autofmt_xdate(rotation=0, ha="center")
    return fig


def context_chart(window, features):
    panels = [("cases", "Dengue admissions per day", ACCENT)]
    for col, title, color in [("rain_mm", "Rainfall (mm)", "#3a86ff"), ("temp_c", "Temperature (°C)", AMBER),
                              ("humidity", "Humidity (%)", TEAL)]:
        if col in features and col in window.columns:
            panels.append((col, title, color))
    n = len(panels)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.7 * rows), facecolor=BG, squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        if i >= n:
            ax.axis("off")
            continue
        col, title, color = panels[i]
        style_axis(ax)
        ax.plot(window.index, window[col].values, color=color, lw=2)
        ax.fill_between(window.index, window[col].values, color=color, alpha=0.10, lw=0)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left", fontweight="bold")
    fig.tight_layout()
    return fig


def kpi(label, value, sub="", accent=False):
    cls = "val accent" if accent else "val"
    return f'<div class="kpi"><div class="lab">{label}</div><div class="{cls}">{value}</div><div class="sub">{sub}</div></div>'


# ------------------------------------------------------------------ load
@st.cache_resource
def load():
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    model = build_model(len(meta["channels"]), meta["params"])
    model.load_state_dict(torch.load(MODEL_DIR / "best_model.pt", map_location="cpu"))
    model.eval()
    daily = pd.read_csv(DAILY_CSV, parse_dates=["date"])
    return model, meta, daily


model, meta, daily = load()
params = meta["params"]
tm = meta.get("test_metrics", {})
data_end = daily["date"].max()

# ------------------------------------------------------------------ hero
html(f"""
<div class="neu"><div class="hero">
<div class="icon">🦟</div>
<div>
<h1>Dengue Admissions Forecaster</h1>
<p>Predicts the next 7 days of reported dengue hospital admissions in Bangladesh from the previous 21 days of admissions and weather.</p>
<span class="chip">⏱ 7-day horizon</span><span class="chip">🪟 21-day window</span>
<span class="chip">🧠 {params['cell'].upper()} · hidden {params['hidden']}</span><span class="chip">📅 data to {data_end:%d %b %Y}</span>
</div></div></div>
""")

# ------------------------------------------------------------------ controls
c1, c2 = st.columns(2)
with c1:
    series = st.selectbox("Region", meta["districts"])
origins = valid_origins(daily, meta, series)
if not origins:
    st.error("No complete 21-day window for this series.")
    st.stop()
recent = origins[-120:][::-1]
with c2:
    origin = st.selectbox("Forecast made from (last observed day)", recent,
                          format_func=lambda d: d.strftime("%a, %d %b %Y"))

dates, pred = forecast(model, meta, daily, series, origin)
g = daily[daily["district"] == series].set_index("date")
cases = g["cases"]
hist = cases[origin - pd.Timedelta(days=29):origin]
actual_future = cases.reindex(dates)
band = tm.get("mae")

last_day = float(hist.iloc[-1])
last7 = float(hist.iloc[-7:].mean())
fut = float(pred.mean())
delta = fut - last7
pct = delta / max(last7, 1.0)
peak_i = int(np.argmax(pred))

if pct > 0.25 and delta >= 5:
    status = ("Rising", RED, "▲", "Admissions are forecast to rise noticeably over the next 7 days. "
              "Early vector control and clearing standing water would help.")
elif pct < -0.25 and delta <= -5:
    status = ("Falling", TEAL, "▼", "Admissions are forecast to fall over the next 7 days.")
else:
    status = ("Stable", ACCENT, "●", "No sharp change is forecast for the next 7 days.")

tab1, tab2, tab3 = st.tabs(["📈  Forecast", "🌦  History & weather", "ℹ️  About the model"])

# ------------------------------------------------------------------ tab 1
with tab1:
    html(f"""
    <div class="neu"><div class="status">
    <div class="dot" style="background:{status[1]}">{status[2]}</div>
    <div><h3>Outlook: {status[0]} ({pct*100:+.0f}% vs last 7 days)</h3><p>{status[3]}</p></div>
    </div></div>
    """)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Last observed day", f"{last_day:.0f}", f"{origin:%d %b %Y}"), unsafe_allow_html=True)
    k2.markdown(kpi("Avg last 7 days", f"{last7:.1f}", "reported admissions / day"), unsafe_allow_html=True)
    k3.markdown(kpi("Forecast avg next 7 days", f"{fut:.1f}", f"{delta:+.1f} vs last 7 days", True), unsafe_allow_html=True)
    k4.markdown(kpi("Peak forecast day", f"{pred[peak_i]:.0f}", f"{dates[peak_i]:%a, %d %b}"), unsafe_allow_html=True)
    st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)

    html(f"""
    <div class="neu"><div class="sect">Admissions: last 30 days and 7-day forecast</div>
    {img_tag(forecast_chart(hist, dates, pred, actual_future, origin, band), "forecast chart")}</div>
    """)

    mx = max(float(pred.max()), 1.0)
    rows = ""
    for d, v, a in zip(dates, pred, actual_future.values):
        actual = "-" if pd.isna(a) else f"{a:.0f}"
        rows += (f"<tr><td>{d:%a, %d %b}</td><td>{v:.1f}</td><td>{actual}</td>"
                 f"<td><div class='track'><div class='fill' style='width:{max(v / mx * 100, 3):.0f}%'></div></div></td></tr>")
    html(f"""
    <div class="neu"><div class="sect">Day-by-day forecast</div>
    <table class="tbl"><tr><th>Date</th><th>Forecast</th><th>Actual</th><th>Relative size</th></tr>{rows}</table></div>
    """)

    csv = pd.DataFrame({"date": dates.date, "forecast_admissions": pred.round(1)}).to_csv(index=False)
    st.download_button("⬇  Download forecast (CSV)", csv, file_name=f"dengue_forecast_{origin:%Y%m%d}.csv",
                       mime="text/csv")

# ------------------------------------------------------------------ tab 2
with tab2:
    window = g[origin - pd.Timedelta(days=119):origin]
    html(f"""
    <div class="neu"><div class="sect">Last 120 days up to {origin:%d %b %Y}</div>
    {img_tag(context_chart(window, meta["features"]), "history and weather")}
    <p class="note" style="margin-top:12px">Admissions are nationwide daily reports. Weather is from Dhaka (NASA POWER).
    Gaps of up to 3 days in the reports are filled by interpolation.</p></div>
    """)

# ------------------------------------------------------------------ tab 3
with tab3:
    a, b = st.columns(2)
    with a:
        if tm:
            mae, rmse = tm.get("mae", float("nan")), tm.get("rmse", float("nan"))
            bmae, brmse = tm.get("baseline_mae", float("nan")), tm.get("baseline_rmse", float("nan"))
            html(f"""
            <div class="neu"><div class="sect">Test-set error (admissions / day)</div>
            <div class="kv"><span>Model MAE</span><span>{mae:.1f}</span></div>
            <div class="kv"><span>Model RMSE</span><span>{rmse:.1f}</span></div>
            <div class="kv"><span>Baseline MAE (repeat last day)</span><span>{bmae:.1f}</span></div>
            <div class="kv"><span>Baseline RMSE</span><span>{brmse:.1f}</span></div>
            </div>
            """)
            if mae > bmae:
                st.info("On the held-out test period the model's error is higher than the simple "
                        "'repeat the last day' baseline. Treat the forecast as indicative only.")
    with b:
        html(f"""
        <div class="neu"><div class="sect">Model and training</div>
        <div class="kv"><span>Architecture</span><span>{params['cell'].upper()} + linear head</span></div>
        <div class="kv"><span>Hidden size / layers</span><span>{params['hidden']} / {params['layers']}</span></div>
        <div class="kv"><span>Dropout</span><span>{params['dropout']:.2f}</span></div>
        <div class="kv"><span>Learning rate</span><span>{params['lr']:.4f}</span></div>
        <div class="kv"><span>Batch size</span><span>{params['batch_size']}</span></div>
        <div class="kv"><span>Windows (train / val / test)</span><span>{meta['n_samples']['train']} / {meta['n_samples']['val']} / {meta['n_samples']['test']}</span></div>
        </div>
        """)

    curve = MODEL_DIR / "loss_curve.png"
    if curve.exists():
        b64 = base64.b64encode(curve.read_bytes()).decode()
        html(f"""
        <div class="neu"><div class="sect">Training and validation loss</div>
        <img alt="loss curve" style="width:100%;max-width:640px;display:block;margin:auto;border-radius:14px;" src="data:image/png;base64,{b64}"/></div>
        """)

    html("""
    <div class="neu"><div class="sect">Data and limitations</div>
    <p class="note"><b>Data.</b> Daily reports of the Directorate General of Health Services (DGHS), Bangladesh,
    as supplied in the Zenodo record 10.5281/zenodo.24107126 (CC BY 4.0), plus daily weather from NASA POWER.</p>
    <p class="note"><b>Admissions are not infections.</b> The series counts reported hospital admissions, nationwide.</p>
    <p class="note"><b>Limits.</b> About 780 training windows, a small test period from 2026, weather from one location,
    and few reports between Aug 2024 and Dec 2025.</p>
    <p class="note"><b>Experiment tracking.</b> All trials and the final model are logged in MLflow.</p></div>
    """)

html("""
<div class="foot">Research and learning project (Programming for AI, 2025-AI-252). Not medical advice.<br/>
Built with PyTorch · Optuna · MLflow · Streamlit</div>
""")