"""Viva demo: load the logged model FROM MLFLOW and make one prediction.   python src/load_from_mlflow.py"""
import json

import mlflow
import mlflow.pytorch
import pandas as pd

from common import DAILY_CSV, MODEL_DIR, ROOT, forecast, valid_origins

mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
info = json.loads((MODEL_DIR / "best_run.json").read_text())
meta = json.loads((MODEL_DIR / "meta.json").read_text())
daily = pd.read_csv(DAILY_CSV, parse_dates=["date"])

print("Loading", info["model_uri"])
try:
    model = mlflow.pytorch.load_model(info["model_uri"])
except Exception as e:  # fallback: rebuild the model from the weights logged in the same run
    print("Full-model load failed (", type(e).__name__, ") -> loading logged state_dict instead")
    import torch
    from mlflow.artifacts import download_artifacts
    from common import build_model
    w = download_artifacts(run_id=info["run_id"], artifact_path="best_model.pt")
    model = build_model(len(meta["channels"]), meta["params"])
    model.load_state_dict(torch.load(w, map_location="cpu"))
    model.eval()

district = meta["districts"][0]
origin = valid_origins(daily, meta, district)[-1]
dates, cases = forecast(model, meta, daily, district, origin)
print(f"\nDistrict: {district}   forecast made from: {origin.date()}")
for d, c in zip(dates, cases):
    print(f"  {d.date()}  predicted admissions: {c:6.1f}")
