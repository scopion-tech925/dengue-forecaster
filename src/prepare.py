"""STEP 2: build the clean daily table.   python src/prepare.py"""
from common import build_dataset, prepare_daily

daily, feats = prepare_daily()
splits, info, meta = build_dataset(daily, feats)
print("\nWindows per split:", meta["n_samples"])
print("Train ends", meta["train_end"], "| validation ends", meta["val_end"])
print("Input shape per sample:", splits["train"][0].shape[1:], "-> target:", splits["train"][1].shape[1:])
if min(meta["n_samples"].values()) == 0:
    raise SystemExit("A split is empty - check the date range / gaps in the data.")
print("OK - data is ready. Next: python src/tune.py --quick")
