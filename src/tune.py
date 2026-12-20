"""STEP 3: Optuna tuning + MLflow tracking + final model.
Quick test:  python src/tune.py --quick
Full run:    python src/tune.py --trials 20 --epochs 30
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import optuna
import pandas as pd
import torch

from common import (DAILY_CSV, MODEL_DIR, ROOT, build_dataset, evaluate, prepare_daily, train_model)

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=20)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--final-epochs", type=int, default=40)
ap.add_argument("--quick", action="store_true", help="3 trials x 3 epochs, just to test the pipeline")
args = ap.parse_args()
if args.quick:
    args.trials, args.epochs, args.final_epochs = 3, 3, 4

EXP = "dengue-forecaster"
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
if mlflow.get_experiment_by_name(EXP) is None:
    mlflow.create_experiment(EXP, artifact_location=(ROOT / "mlartifacts").as_uri())
mlflow.set_experiment(EXP)

if DAILY_CSV.exists():
    daily = pd.read_csv(DAILY_CSV, parse_dates=["date"])
    meta_feats = [c for c in daily.columns if c not in ("district", "date", "cases")]
else:
    daily, meta_feats = prepare_daily()
splits, info, meta = build_dataset(daily, meta_feats)
print("Windows:", meta["n_samples"], "| channels:", len(meta["channels"]))


def objective(trial):
    params = {
        "cell": trial.suggest_categorical("cell", ["lstm", "gru"]),
        "hidden": trial.suggest_categorical("hidden", [32, 64, 128]),
        "layers": trial.suggest_int("layers", 1, 3),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
    }
    with mlflow.start_run(run_name=f"trial_{trial.number}"):
        mlflow.set_tag("stage", "trial")
        mlflow.log_params(params)

        def cb(ep, tr, va):
            mlflow.log_metrics({"train_loss": tr, "val_loss": va}, step=ep)

        model, hist, best = train_model(splits, params, epochs=args.epochs, patience=5, on_epoch=cb)
        ev = evaluate(model, *splits["val"], meta)
        mlflow.log_metrics({"best_val_loss": best, "val_mae": ev["mae"], "val_rmse": ev["rmse"]})
    return best


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
for _ in range(args.trials):
    study.optimize(objective, n_trials=1)
    print(f"trial {len(study.trials):>2}/{args.trials}  val_loss={study.trials[-1].value:.4f}  best={study.best_value:.4f}")

best_params = study.best_params
print("\nBest params:", best_params)

with mlflow.start_run(run_name="best_final") as run:
    mlflow.set_tag("stage", "final")
    mlflow.log_params(best_params)
    mlflow.log_params({"window": meta["window"], "horizon": meta["horizon"], "n_trials": args.trials,
                       "train_end": meta["train_end"], "val_end": meta["val_end"]})

    def cb(ep, tr, va):
        mlflow.log_metrics({"train_loss": tr, "val_loss": va}, step=ep)

    model, hist, best = train_model(splits, best_params, epochs=args.final_epochs, patience=8, on_epoch=cb)
    test = evaluate(model, *splits["test"], meta)
    val = evaluate(model, *splits["val"], meta)
    mlflow.log_metrics({"test_mae": test["mae"], "test_rmse": test["rmse"],
                        "baseline_test_mae": test["baseline_mae"], "baseline_test_rmse": test["baseline_rmse"],
                        "val_mae": val["mae"], "best_epoch": hist["best_epoch"]})

    # loss curves -> overfitting point
    plt.figure(figsize=(7, 4))
    plt.plot(hist["train"], label="train loss")
    plt.plot(hist["val"], label="validation loss")
    plt.axvline(hist["best_epoch"], color="red", ls="--", label=f"best epoch ({hist['best_epoch']})")
    plt.xlabel("epoch"); plt.ylabel("Huber loss"); plt.legend(); plt.title("Loss curves")
    plt.tight_layout()
    MODEL_DIR.mkdir(exist_ok=True)
    plt.savefig(MODEL_DIR / "loss_curve.png", dpi=120)
    mlflow.log_artifact(str(MODEL_DIR / "loss_curve.png"))

    meta["params"] = best_params
    meta["test_metrics"] = test
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    torch.save(model.state_dict(), MODEL_DIR / "best_model.pt")
    mlflow.log_artifact(str(MODEL_DIR / "meta.json"))
    mlflow.log_artifact(str(MODEL_DIR / "best_model.pt"))
    try:
        mlflow.pytorch.log_model(model, name="model", serialization_format="pickle")
    except TypeError:
        mlflow.pytorch.log_model(model, artifact_path="model")

    run_id = run.info.run_id
    (MODEL_DIR / "best_run.json").write_text(json.dumps(
        {"run_id": run_id, "model_uri": f"runs:/{run_id}/model", "experiment": EXP}, indent=2))

print("\n==== RESULTS (test set, real case counts) ====")
print(f"Model    MAE {test['mae']:.2f}   RMSE {test['rmse']:.2f}")
print(f"Baseline MAE {test['baseline_mae']:.2f}   RMSE {test['baseline_rmse']:.2f}   (repeat last day)")
print(f"Best epoch: {hist['best_epoch']}   |   run id: {run_id}")
print("Open MLflow:  mlflow ui --backend-store-uri sqlite:///mlflow.db")
