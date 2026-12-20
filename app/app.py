"""Streamlit app.   streamlit run app/app.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import streamlit as st
import torch

from common import DAILY_CSV, MODEL_DIR, build_model, forecast, valid_origins

st.set_page_config(page_title="Dengue Forecaster", page_icon="🦟", layout="centered")


@st.cache_resource
def load():
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    model = build_model(len(meta["channels"]), meta["params"])
    model.load_state_dict(torch.load(MODEL_DIR / "best_model.pt", map_location="cpu"))
    model.eval()
    daily = pd.read_csv(DAILY_CSV, parse_dates=["date"])
    return model, meta, daily


model, meta, daily = load()

st.title("🦟 Dengue Admissions Forecaster")
st.caption("Predicts the next 7 days of reported hospital dengue admissions in Bangladesh districts "
           "from the previous 21 days of admissions and weather.")

district = st.selectbox("District", meta["districts"])
origins = valid_origins(daily, meta, district)
if not origins:
    st.error("No complete 21-day window for this district.")
    st.stop()
recent = origins[-90:][::-1]
origin = st.selectbox("Forecast made from (last observed day)", recent, format_func=lambda d: d.strftime("%Y-%m-%d"))

dates, pred = forecast(model, meta, daily, district, origin)
g = daily[daily["district"] == district].set_index("date")["cases"]
hist = g[origin - pd.Timedelta(days=29):origin]
actual_future = g.reindex(dates)

chart = pd.DataFrame(index=hist.index.union(dates))
chart["Actual"] = hist.reindex(chart.index)
chart["Actual (next 7 days)"] = actual_future.reindex(chart.index)
chart["Forecast"] = pd.Series(pred, index=dates).reindex(chart.index)
st.line_chart(chart)

last7 = hist.iloc[-7:].mean()
trend = pred.mean() - last7
c1, c2, c3 = st.columns(3)
c1.metric("Avg last 7 days", f"{last7:.1f}")
c2.metric("Forecast avg next 7 days", f"{pred.mean():.1f}", f"{trend:+.1f}")
c3.metric("Peak forecast day", f"{pred.max():.1f}")
if trend > 0.25 * max(last7, 1):
    st.warning("Admissions are forecast to RISE noticeably. Consider clearing standing water / vector control.")
else:
    st.success("No sharp rise forecast for the next week.")

st.dataframe(pd.DataFrame({"date": dates.date, "forecast admissions": pred.round(1)}), hide_index=True)

with st.expander("Model details"):
    tm = meta.get("test_metrics", {})
    st.write(f"Model: {meta['params']}")
    st.write(f"Test MAE {tm.get('mae', float('nan')):.2f} vs repeat-last-day baseline {tm.get('baseline_mae', float('nan')):.2f}")
    st.write("Data: DGHS Bangladesh hospital admissions + NASA POWER weather (Zenodo, CC BY 4.0). "
             "Admissions are not total infections. Research/educational use only, not medical advice.")
