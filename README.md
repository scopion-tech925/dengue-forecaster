# Dengue Admissions Forecaster (PyTorch + Optuna + MLflow)

Forecasts the next 7 days of reported dengue hospital admissions per district in Bangladesh
from the previous 21 days of admissions + weather.

**Data:** Bangladesh Daily Dengue Surveillance and Meteorological Dataset (2019-2026),
Hossen & Hossain, Zenodo, DOI 10.5281/zenodo.24107126, CC BY 4.0
(DGHS Bangladesh admissions + NASA POWER weather). Admissions are not total infections.

## Run locally
```bash
python -m venv venv && venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
# put the downloaded zip in data/raw/
python src/inspect_data.py        # unzip + look at the data
python src/prepare.py             # clean daily table + window check
python src/tune.py --quick        # 1-2 min pipeline test
python src/tune.py --trials 20    # full Optuna search, logged to MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000
python src/load_from_mlflow.py    # load logged model + predict
streamlit run app/app.py          # web app
```

## Design
- Split chronologically (train/val/test), scaling fitted on train only, no window crosses a gap or a district.
- Input window `(batch, 21, channels)` -> LSTM/GRU -> last step -> Linear -> `(batch, 7)`.
- Loss: Huber on log1p(cases) (counts are skewed, spikes shouldn't dominate).
- Baseline: repeat the last observed day for 7 days.
- Optuna tunes cell, hidden size, layers, dropout, learning rate, batch size; every trial is an MLflow run.
