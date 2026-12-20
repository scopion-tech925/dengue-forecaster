"""STEP 2a: read every DGHS daily-report PDF and pull out the nationwide numbers.
Output: data/interim/dengue_pdf_extract.csv   (re-run safely: already-read files are skipped)
    python src/extract_pdfs.py
The last row of each report's table is "whole country total":
    govt new | private new | TOTAL NEW (last 24h) | cumulative admitted | deaths | discharged | currently admitted
"""
import logging
import re
import sys
from pathlib import Path

import pandas as pd
import pdfplumber

logging.getLogger("pdfminer").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
OUT = INTERIM / "dengue_pdf_extract.csv"

DATE_RE = re.compile(r"(20\d{2})[_-]?(\d{2})[_-]?(\d{2})")
TR = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")      # Bengali digits -> 0-9
TOK = r"([০-৯0-9][০-৯0-9,]*)"
ROW = re.compile(r"(?:^|\s)" + r"\s+".join([TOK] * 7) + r"\s*$")


def date_from_name(name):
    m = DATE_RE.search(name)
    if not m:
        return None
    try:
        return pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def last_total_row(page_text):
    last = None
    for line in page_text.splitlines():
        m = ROW.search(line.strip())
        if m:
            last = [int(x.translate(TR).replace(",", "")) for x in m.groups()]
    return last


def read_pdf(path):
    """Scan pages from the end backwards until the 7-number grand-total row is found."""
    with pdfplumber.open(path) as pdf:
        for page in reversed(pdf.pages):
            row = last_total_row(page.extract_text() or "")
            if row:
                return row
    return None


def main():
    files = [p for p in RAW_DIR.rglob("*.pdf") if "__MACOSX" not in str(p)]
    # one file per date; prefer names without "(1)" duplicates
    by_date = {}
    for p in sorted(files):
        d = date_from_name(p.name)
        if d is None:
            continue
        if d not in by_date or "(1)" in by_date[d].name:
            by_date[d] = p
    print(f"{len(files)} PDFs found, {len(by_date)} distinct dates.")

    INTERIM.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(OUT, parse_dates=["date"]) if OUT.exists() else pd.DataFrame()
    done_files = set(done["file"]) if len(done) else set()
    rows = done.to_dict("records") if len(done) else []

    todo = [(d, p) for d, p in sorted(by_date.items()) if p.name not in done_files]
    for i, (d, p) in enumerate(todo, 1):
        try:
            r = read_pdf(p)
        except Exception as e:                       # corrupt / odd PDF
            r, err = None, type(e).__name__
        rec = {"date": d, "file": p.name, "new_cases": None, "cum_cases": None, "status": "FAILED"}
        if r:
            govt, priv, new, cum, deaths, disch, cur = r
            ok = (govt + priv == new) and new <= cum and cum >= disch
            rec.update(new_cases=new, cum_cases=cum, deaths_cum=deaths, status="OK" if ok else "CHECK")
        rows.append(rec)
        if i % 50 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} read")
            pd.DataFrame(rows).to_csv(OUT, index=False)   # save progress
    df = pd.DataFrame(rows).sort_values("date")
    df.to_csv(OUT, index=False)
    print("\nStatus counts:\n", df["status"].value_counts().to_string())
    bad = df[df["status"] != "OK"]
    if len(bad):
        print("\nFiles that need a look (send me these names):")
        print(bad["file"].head(15).to_string(index=False))
    ok = df[df["status"] == "OK"]
    print(f"\nUsable days: {len(ok)}  ({ok['date'].min().date()} to {ok['date'].max().date()})")
    print("Saved", OUT)


if __name__ == "__main__":
    sys.exit(main())
