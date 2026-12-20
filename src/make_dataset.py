"""STEP 2b: PDF numbers + NASA POWER weather (Dhaka) -> data/raw/bangladesh_daily.csv
    python src/make_dataset.py
If the weather download fails (network), the script prints a URL: open it in your browser,
save the page as data/interim/<name shown>.json, and run this script again.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
LAT, LON = 23.8103, 90.4125            # Dhaka (most reported cases)
MAX_DAILY = 5000                        # anything above is treated as a reading error

ex = pd.read_csv(INTERIM / "dengue_pdf_extract.csv", parse_dates=["date"]).sort_values("date")
ex = ex.drop_duplicates("date").reset_index(drop=True)
ex = ex[ex["date"] >= "2021-12-13"].reset_index(drop=True)

# cases: the "last 24 hours" figure; if missing, difference of the cumulative total on consecutive days
ex["cases"] = ex["new_cases"].where(ex["status"] == "OK")
prev_cum = ex["cum_cases"].shift(1)
consec = (ex["date"].diff().dt.days == 1) & (ex["date"].dt.year == ex["date"].shift(1).dt.year)
fill = (ex["cum_cases"] - prev_cum).where(consec)
ex["cases"] = ex["cases"].fillna(fill)
ex.loc[(ex["cases"] < 0) | (ex["cases"] > MAX_DAILY), "cases"] = np.nan
ex = ex.dropna(subset=["cases"])
print(f"Days with a usable case count: {len(ex)}  ({ex['date'].min().date()} to {ex['date'].max().date()})")

start, end = ex["date"].min(), ex["date"].max()
cache = INTERIM / f"weather_{start:%Y%m%d}_{end:%Y%m%d}.json"
if not cache.exists():
    url = ("https://power.larc.nasa.gov/api/temporal/daily/point?parameters=T2M,T2M_MAX,PRECTOTCORR,RH2M"
           f"&community=AG&longitude={LON}&latitude={LAT}&start={start:%Y%m%d}&end={end:%Y%m%d}&format=JSON")
    print("Downloading weather from NASA POWER ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        cache.write_bytes(urllib.request.urlopen(req, timeout=300).read())
    except Exception as e:
        print(f"\nWeather download failed ({type(e).__name__}).")
        print("Open this URL in your browser:\n", url)
        print("Save the page as:", cache)
        print("Then run this script again.")
        sys.exit(1)

p = json.loads(cache.read_text())["properties"]["parameter"]
w = pd.DataFrame({"temp_c": p["T2M"], "temp_max_c": p["T2M_MAX"], "rain_mm": p["PRECTOTCORR"], "humidity": p["RH2M"]})
w.index = pd.to_datetime(w.index, format="%Y%m%d")
w = w.replace(-999, np.nan).replace(-999.0, np.nan)

out = ex[["date", "cases"]].merge(w, left_on="date", right_index=True, how="left")
out.insert(1, "district", "Bangladesh")
out = out.rename(columns={"cases": "dengue_cases"})
RAW_DIR.mkdir(parents=True, exist_ok=True)
dest = RAW_DIR / "bangladesh_daily.csv"
out.to_csv(dest, index=False, date_format="%Y-%m-%d")
print(out.describe().round(1).to_string())
print("\nSaved", dest, "-> next: python src/prepare.py")
