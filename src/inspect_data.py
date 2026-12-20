"""STEP 1: unzip the Zenodo download and show what is inside.
Put the zip (or the extracted files) in data/raw/, then run:  python src/inspect_data.py
"""
import zipfile
from pathlib import Path

import pandas as pd

from common import RAW_DIR, _detect, _read_any

RAW_DIR.mkdir(parents=True, exist_ok=True)
for z in RAW_DIR.glob("*.zip"):
    out = RAW_DIR / "unzipped"
    if not out.exists():
        print(f"Unzipping {z.name} ...")
        with zipfile.ZipFile(z) as f:
            f.extractall(out)

print("\n=== FILES ===")
for p in sorted(RAW_DIR.rglob("*")):
    if p.is_file() and "__MACOSX" not in str(p):
        print(f"{p.stat().st_size / 1e6:9.1f} MB  {p.relative_to(RAW_DIR)}")

for p in sorted(RAW_DIR.rglob("*")):
    if p.suffix.lower() in {".csv", ".xlsx", ".xls"} and "__MACOSX" not in str(p):
        print(f"\n=== {p.name} ===")
        df = _read_any(p)
        print("shape:", df.shape)
        print("columns:", list(df.columns))
        print(df.head(3).to_string())
        d, di, c = _detect(df)
        print(f"auto-detected -> date={d!r}  district={di!r}  cases={c!r}")
        if d:
            dd = pd.to_datetime(df[d], errors="coerce")
            print("date range:", dd.min(), "->", dd.max())
        if di:
            print("districts:", df[di].nunique(), df[di].unique()[:15])
        print("missing values (top):")
        print(df.isna().sum().sort_values(ascending=False).head(5).to_string())
