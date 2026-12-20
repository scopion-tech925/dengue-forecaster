"""Shared code: data loading, windowing, Dataset, model, training, metrics."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
DAILY_CSV = PROC_DIR / "daily.csv"

# ---- Set these ONLY if auto-detection picks the wrong column ----------------
DATE_COL = None       # e.g. "Date"
DISTRICT_COL = None   # e.g. "District"
CASES_COL = None      # e.g. "Dengue_Cases"
# -----------------------------------------------------------------------------

WINDOW = 21    # days of history given to the model
HORIZON = 7    # days ahead to predict
SEED = 42
# numeric columns matching this are NOT used as inputs (we build our own history)
EXCLUDE_PATTERN = r"lag|roll|_ma\b|^ma_|ewm|std|trend|diff|pct|cum|ratio|month|dayofweek|day_of|week|year|^id$|index|target|next"


# =============================== DATA LOADING ================================
def _read_any(path):
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    return pd.read_excel(path)


def _pick(df, include, exclude=()):
    for key in include:
        for c in df.columns:
            n = str(c).lower()
            if key in n and not any(e in n for e in exclude):
                return c
    return None


def _detect(df):
    date_c = DATE_COL or _pick(df, ["date", "time", "day"], ["update"])
    dist_c = DISTRICT_COL or _pick(df, ["district", "division", "city", "region", "location", "area", "name"])
    bad = ["lag", "roll", "_ma", "ma_", "mean", "std", "cum", "pred", "forecast", "next", "target"]
    cases_c = CASES_COL or _pick(df, ["new_case", "cases", "case", "admission", "admitted", "patient", "dengue"], bad)
    return date_c, dist_c, cases_c


def load_raw():
    files = [p for p in RAW_DIR.rglob("*")
             if p.suffix.lower() in {".csv", ".xlsx", ".xls"}
             and "__MACOSX" not in str(p) and not p.name.startswith("._")]
    if not files:
        raise SystemExit("No CSV/Excel files found under data/raw. Run: python src/inspect_data.py")
    frames = []
    for p in files:
        df = _read_any(p)
        df["_source"] = p.stem
        frames.append(df)
    # group files by identical column set; keep the biggest group that has a date column
    groups = {}
    for df in frames:
        key = tuple(c for c in df.columns if c != "_source")
        groups.setdefault(key, []).append(df)
    best = None
    for key, dfs in groups.items():
        if _detect(dfs[0])[0] is None:
            continue
        rows = sum(len(d) for d in dfs)
        if best is None or rows > best[0]:
            best = (rows, dfs)
    if best is None:
        raise SystemExit("No table with a date column found. Run: python src/inspect_data.py")
    df = pd.concat(best[1], ignore_index=True)
    print(f"Using {len(best[1])} file(s), {len(df):,} rows.")
    return df


def _parse_dates(col):
    """Parse dates; decides day-first vs month-first from the data (e.g. 15-03-2024 => day-first)."""
    if pd.api.types.is_datetime64_any_dtype(col):
        return col
    s = col.astype(str).str.strip()
    parts = s.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}")
    if parts.notna().all(axis=1).mean() > 0.5:
        first, second = pd.to_numeric(parts[0], errors="coerce"), pd.to_numeric(parts[1], errors="coerce")
        dayfirst = bool((first > 12).any()) or not bool((second > 12).any())  # ambiguous -> day-first (Bangladesh)
        return pd.to_datetime(s, dayfirst=dayfirst, errors="coerce")
    return pd.to_datetime(s, errors="coerce")


def prepare_daily():
    """Raw files -> clean daily table (district, date, cases, features...)."""
    df = load_raw()
    date_c, dist_c, cases_c = _detect(df)
    print(f"Detected  date={date_c!r}  district={dist_c!r}  cases={cases_c!r}")
    if date_c is None or cases_c is None:
        raise SystemExit("Could not detect date/cases column. Set DATE_COL / CASES_COL at the top of src/common.py")

    df["date"] = _parse_dates(df[date_c])
    df = df.dropna(subset=["date"])
    df["district"] = df[dist_c].astype(str).str.strip() if dist_c else (
        df["_source"] if df["_source"].nunique() > 1 else "ALL")
    df["cases"] = pd.to_numeric(df[cases_c], errors="coerce")

    skip = {cases_c, "cases", date_c, dist_c}
    feats = [c for c in df.select_dtypes("number").columns
             if c not in skip and not re.search(EXCLUDE_PATTERN, str(c).lower())]
    feats = [c for c in feats if df[c].isna().mean() < 0.3 and df[c].nunique() > 1]
    print(f"Input features ({len(feats)}): {feats}")

    df = df[["district", "date", "cases"] + feats]
    if df.duplicated(["district", "date"]).any():
        agg = {"cases": lambda s: s.sum(min_count=1)}
        agg.update({f: "mean" for f in feats})
        df = df.groupby(["district", "date"], as_index=False).agg(agg)

    out = []
    for d, g in df.groupby("district"):
        g = g.set_index("date").sort_index().asfreq("D")
        cols = ["cases"] + feats
        g[cols] = g[cols].interpolate(limit=3, limit_direction="both")
        g["cases"] = g["cases"].clip(lower=0)
        g["district"] = d
        if g["cases"].notna().sum() >= WINDOW + HORIZON + 100:
            out.append(g.reset_index()[["district", "date", "cases"] + feats])
        else:
            print(f"  dropping district {d!r}: too little data")
    daily = pd.concat(out, ignore_index=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(DAILY_CSV, index=False)
    print(f"Saved {DAILY_CSV}  ({len(daily):,} rows, {daily['district'].nunique()} districts, "
          f"{daily['date'].min().date()} to {daily['date'].max().date()})")
    return daily, feats


# ============================ WINDOWS / DATASET ==============================
def raw_channels(g, features, districts, district):
    """Unscaled model inputs for one district: [log1p(cases), weather..., doy_sin, doy_cos, district one-hot]."""
    cases_log = np.log1p(g["cases"].to_numpy(dtype=float))[:, None]
    feats = g[features].to_numpy(dtype=float) if features else np.zeros((len(g), 0))
    doy = g["date"].dt.dayofyear.to_numpy()
    sin = np.sin(2 * np.pi * doy / 365.25)[:, None]
    cos = np.cos(2 * np.pi * doy / 365.25)[:, None]
    onehot = np.zeros((len(g), len(districts)))
    onehot[:, districts.index(district)] = 1.0
    return np.hstack([cases_log, feats, sin, cos, onehot]).astype(np.float32)


def channel_names(features, districts):
    return ["cases_log1p"] + list(features) + ["doy_sin", "doy_cos"] + [f"district={d}" for d in districts]


def build_dataset(daily, features):
    """Chronological split + scaling (fit on train only) + sliding windows."""
    daily = daily.sort_values(["district", "date"]).reset_index(drop=True)
    districts = sorted(daily["district"].unique().tolist())
        # split on days that actually have a case count (the data has long gaps)
    dates = np.sort(daily.loc[daily["cases"].notna(), "date"].unique())
    t1 = pd.Timestamp(dates[int(len(dates) * 0.70)])   # end of train
    t2 = pd.Timestamp(dates[int(len(dates) * 0.85)])   # end of validation

    per_district = {d: daily[daily["district"] == d].reset_index(drop=True) for d in districts}
    raws = {d: raw_channels(g, features, districts, d) for d, g in per_district.items()}

    train_rows = np.vstack([raws[d][(per_district[d]["date"] <= t1).to_numpy()] for d in districts])
    mean = np.nanmean(train_rows, axis=0)
    std = np.nanstd(train_rows, axis=0)
    std[std < 1e-6] = 1.0
    n_dist = len(districts)           # one-hot / sin / cos are left unscaled
    mean[-(n_dist + 2):] = 0.0
    std[-(n_dist + 2):] = 1.0

    Xs, ys, origins, dist_idx = [], [], [], []
    for di, d in enumerate(districts):
        R = (raws[d] - mean) / std
        T = len(R)
        n = T - WINDOW - HORIZON + 1
        if n <= 0:
            continue
        Xw = sliding_window_view(R, WINDOW, axis=0)[:n].transpose(0, 2, 1)
        yw = sliding_window_view(R[:, 0], HORIZON)[WINDOW:WINDOW + n]
        org = per_district[d]["date"].to_numpy()[WINDOW - 1:WINDOW - 1 + n]
        ok = ~np.isnan(Xw).any(axis=(1, 2)) & ~np.isnan(yw).any(axis=1)
        Xs.append(Xw[ok]); ys.append(yw[ok]); origins.append(org[ok]); dist_idx.append(np.full(ok.sum(), di))
    X = np.concatenate(Xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.float32)
    origins = pd.to_datetime(np.concatenate(origins))
    dist_idx = np.concatenate(dist_idx)

    target_end = origins + pd.Timedelta(days=HORIZON)
    masks = {
        "train": np.asarray(target_end <= t1),
        "val": np.asarray((origins > t1) & (target_end <= t2)),
        "test": np.asarray(origins > t2),
    }
    splits = {k: (X[m], y[m]) for k, m in masks.items()}
    info = {k: {"origins": origins[m], "district": dist_idx[m]} for k, m in masks.items()}
    meta = {
        "features": list(features), "districts": districts,
        "channels": channel_names(features, districts),
        "mean": mean.tolist(), "std": std.tolist(),
        "window": WINDOW, "horizon": HORIZON,
        "train_end": str(t1.date()), "val_end": str(t2.date()),
        "n_samples": {k: int(m.sum()) for k, m in masks.items()},
    }
    return splits, info, meta


class DengueDataset(Dataset):
    """One item = (21-day input window [WINDOW, channels], next-7-day target [HORIZON])."""

    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


# ================================== MODEL ====================================
class Forecaster(nn.Module):
    """(batch, 21, C) -> RNN -> (batch, 21, hidden) -> last step -> Linear -> (batch, 7)."""

    def __init__(self, n_in, hidden=64, layers=2, dropout=0.2, horizon=HORIZON, cell="lstm"):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(n_in, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, horizon))

    
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]) + x[:, -1, 0:1]


def build_model(n_in, params):
    return Forecaster(n_in, hidden=params["hidden"], layers=params["layers"],
                      dropout=params["dropout"], cell=params["cell"])


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================================ TRAINING ===================================
def train_model(splits, params, epochs=30, patience=6, on_epoch=None):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = get_device()
    (Xtr, ytr), (Xv, yv) = splits["train"], splits["val"]
    model = build_model(Xtr.shape[2], params).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"])
    loss_fn = nn.HuberLoss()          # robust to outbreak spikes, on log-scaled counts
    tr_dl = DataLoader(DengueDataset(Xtr, ytr), batch_size=params["batch_size"], shuffle=True)
    va_dl = DataLoader(DengueDataset(Xv, yv), batch_size=512)

    best, best_state, bad = float("inf"), None, 0
    hist = {"train": [], "val": []}
    for ep in range(epochs):
        model.train()
        tot = n = 0
        for xb, yb in tr_dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()                  # 1. clear old gradients
            loss = loss_fn(model(xb), yb)    # 2-3. forward pass + loss
            loss.backward()                  # 4. backpropagate
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()                       # 5. update weights
            tot += loss.item() * len(xb); n += len(xb)
        tr_loss = tot / n

        model.eval()                         # turns dropout off
        vt = vn = 0
        with torch.no_grad():                # no gradients needed -> faster, less memory
            for xb, yb in va_dl:
                xb, yb = xb.to(dev), yb.to(dev)
                vt += loss_fn(model(xb), yb).item() * len(xb); vn += len(xb)
        va_loss = vt / vn
        hist["train"].append(tr_loss); hist["val"].append(va_loss)
        if on_epoch:
            on_epoch(ep, tr_loss, va_loss)
        if va_loss < best - 1e-6:
            best, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.cpu().eval()
    hist["best_epoch"] = int(np.argmin(hist["val"]))
    return model, hist, best


def to_cases(scaled, meta):
    """Undo scaling + log1p -> real case counts."""
    return np.clip(np.expm1(scaled * meta["std"][0] + meta["mean"][0]), 0, None)


def predict_scaled(model, X):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            outs.append(model(torch.from_numpy(X[i:i + 1024]).float()).numpy())
    return np.concatenate(outs)


def evaluate(model, X, y, meta):
    """MAE/RMSE in real case counts, plus a 'repeat the last day' baseline."""
    pred = to_cases(predict_scaled(model, X), meta)
    true = to_cases(y, meta)
    base = np.repeat(to_cases(X[:, -1, 0], meta)[:, None], y.shape[1], axis=1)
    f = lambda a, b: (float(np.abs(a - b).mean()), float(np.sqrt(((a - b) ** 2).mean())))
    mae, rmse = f(pred, true)
    bmae, brmse = f(base, true)
    return {"mae": mae, "rmse": rmse, "baseline_mae": bmae, "baseline_rmse": brmse}


# =============================== FORECASTING =================================
def _scaled_history(daily, meta, district):
    g = daily[daily["district"] == district].sort_values("date").reset_index(drop=True)
    R = raw_channels(g, meta["features"], meta["districts"], district)
    Rs = (R - np.array(meta["mean"], dtype=np.float32)) / np.array(meta["std"], dtype=np.float32)
    return g, Rs


def valid_origins(daily, meta, district):
    """Dates on which a full 21-day window exists (no gaps)."""
    g, Rs = _scaled_history(daily, meta, district)
    ok = (~np.isnan(Rs).any(axis=1)).astype(int)
    full = pd.Series(ok).rolling(meta["window"]).sum().to_numpy() == meta["window"]
    return list(g.loc[full, "date"])


def forecast(model, meta, daily, district, origin):
    """Forecast the 7 days after `origin` using the 21 days ending at `origin`."""
    g, Rs = _scaled_history(daily, meta, district)
    i = int(g.index[g["date"] == pd.Timestamp(origin)][0])
    x = Rs[i - meta["window"] + 1:i + 1]
    if x.shape[0] < meta["window"] or np.isnan(x).any():
        raise ValueError("Not enough complete history before this date.")
    pred = predict_scaled(model, x[None])[0]
    dates = pd.date_range(pd.Timestamp(origin) + pd.Timedelta(days=1), periods=meta["horizon"])
    return dates, to_cases(pred, meta)
