<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=220&section=header&text=Dengue%20Admissions%20Forecaster&fontSize=42&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=7-day%20outbreak%20forecasting%20for%20Bangladesh%20with%20PyTorch%20%2B%20Optuna%20%2B%20MLflow&descAlignY=60&descSize=16" alt="Dengue Admissions Forecaster banner" />

<a href="https://git.io/typing-svg">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1200&color=2E86DE&center=true&vCenter=true&width=700&lines=Forecast+the+next+7+days+of+dengue+admissions;21+days+of+admissions+%2B+weather+in%2C+7+days+out;GRU%2FLSTM+tuned+with+Optuna;Every+experiment+tracked+in+MLflow;Served+through+a+Streamlit+web+app" alt="Typing animation" />
</a>

<br/>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GRU%20%2F%20LSTM-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-20%20trials-4B8BBE?style=for-the-badge)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Arrays-013243?style=for-the-badge&logo=numpy&logoColor=white)

**Programming for AI (2025-AI-252) · Project 3: PyTorch + MLflow**

[🌐 Live Web App](https://dengue-forecaster-bangladesh.streamlit.app/) &nbsp;•&nbsp; [📊 Results](#-results) &nbsp;•&nbsp; [🚀 Quick Start](#-quick-start) &nbsp;•&nbsp; [🧪 Reproduce](#-reproduce-everything)

</div>

---

## 📑 Contents

[Overview](#-overview) · [Data](#-data) · [Architecture](#-architecture) · [Model](#-model) · [Results](#-results) · [Limitations](#-limitations) · [Quick Start](#-quick-start) · [Reproduce](#-reproduce-everything) · [MLflow](#-mlflow-tracking) · [Structure](#-project-structure) · [Contributing changes](#-updating-this-repository) · [Acknowledgements](#-acknowledgements)

---

## 🦟 Overview

Dengue admissions in Bangladesh rise and fall with the weather: rain, heat and humidity build up before cases climb. Health teams need advance notice to clear standing water and run vector control, but daily reports only describe what has already happened.

This project turns the **last 21 days of reported hospital admissions and weather** into a **7-day forecast** of nationwide dengue admissions.

| | |
|---|---|
| 🎯 **Task** | Forecast daily new dengue hospital admissions, 7 days ahead |
| 📥 **Input** | 21-day window: admissions, temperature, max temperature, rainfall, humidity, seasonality |
| 🧠 **Model** | GRU / LSTM + linear head, tuned with Optuna |
| 📈 **Tracking** | Every trial and the final model logged in MLflow |
| 🖥️ **App** | Streamlit: pick a date, see the 7-day forecast and a trend warning |

> ⚠️ Research and learning project. Not medical advice.

---

## 🗂️ Data

| Part | Source |
|---|---|
| 🏥 Daily new dengue admissions (nationwide) | DGHS Bangladesh daily dengue reports (PDFs) supplied in the Zenodo record *Bangladesh Daily Dengue Surveillance and Meteorological Dataset (2019-2026)*, DOI [10.5281/zenodo.24107126](https://zenodo.org/records/24107126), CC BY 4.0 |
| 🌦️ Weather for Dhaka: temperature, max temperature, rainfall, humidity | [NASA POWER](https://power.larc.nasa.gov/) daily API |

**How the dataset is built**

1. `extract_pdfs.py` reads the grand-total row of every report PDF (about 1,000 files) and keeps the "new admissions in the last 24 hours" figure.
2. `make_dataset.py` joins it with Dhaka weather into `bangladesh_daily.csv`.
3. `prepare.py` builds one continuous daily table (gaps of up to 3 days are interpolated).

**Usable range:** 965 days, 13 Dec 2021 to 28 Jun 2026, with a sparse stretch from Aug 2024 to Dec 2025.

> These are **reported hospital admissions**, not total infections, and the series is **nationwide** rather than per district.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[📄 DGHS report PDFs] -->|extract_pdfs.py| B[(Daily admissions)]
    W[🌦️ NASA POWER weather] -->|make_dataset.py| C[(bangladesh_daily.csv)]
    B --> C
    C -->|prepare.py| D[Daily table + 21-day windows]
    D -->|chronological split<br/>scaling on train only| E[PyTorch Dataset and DataLoader]
    E -->|tune.py| F{{Optuna: 20 trials}}
    F -->|each trial| G[(MLflow runs)]
    F -->|best params| H[🏆 Final GRU/LSTM]
    H --> G
    H -->|best_model.pt + meta.json| I[🖥️ Streamlit app]
    G -->|load_from_mlflow.py| J[Live prediction]
```

---

## 🧠 Model

| Item | Choice |
|---|---|
| **Input** | `(batch, 21, 8)`: log-scaled admissions, 4 weather variables, day-of-year sin/cos, district indicator |
| **Network** | GRU or LSTM → last time step → Linear → 7 outputs |
| **Output** | Added to the last observed value, so the model learns the *change* from the most recent day |
| **Loss** | Huber loss on log1p(admissions): counts are skewed and spikes should not dominate |
| **Regularisation** | Dropout, gradient clipping, early stopping on validation loss |
| **Split** | Chronological train / validation / test, scaling fitted on training data only, no window crosses a gap |
| **Windows** | Train 778 · Validation 95 · Test 37 |
| **Baseline** | Repeat the last observed day for 7 days |
| **Tuning** | Optuna over cell type, hidden size, layers, dropout, learning rate, batch size |

<details>
<summary><b>🔍 Tensor shapes through the network (click to expand)</b></summary>

```
Input window            (batch, 21, 8)
GRU / LSTM output       (batch, 21, hidden)
Last time step          (batch, hidden)
Linear head             (batch, 7)
+ last observed value   (batch, 7)   <- predicted admissions (log scale), converted back to counts
```

</details>

---

## 📊 Results

Test-set error in real admission counts (lower is better):

| Model | MAE | RMSE |
|---|---:|---:|
| 🏆 Final model (best of 20 Optuna trials) | 41.08 | 52.75 |
| 📏 Baseline: repeat last day | **29.10** | **39.25** |
| First version (before predicting the change from the last day) | 43.51 | 56.13 |

**Best parameters:** GRU · hidden size 32 · 1 layer · dropout 0.03 · learning rate 0.0054 · batch size 128 · best epoch 27

### Loss curve

<div align="center">
  <img src="models/loss_curve.png" width="560" alt="Training and validation loss curves with the best epoch marked" />
</div>

### 💡 Honest reading of the results

**The model does not beat the simple baseline on the test set.** Likely reasons:

- The test set is small (37 windows, all from 2026, a low-season period), so the estimate is noisy.
- Only about 780 training windows, and the training years include the record 2023 outbreak, so case levels differ a lot from 2026.
- Daily hospital admissions are noisy, and "repeat yesterday" is a strong baseline for such a series.

The change to predict the difference from the last day did lower the validation loss (0.052 to 0.048), but not enough to beat the baseline on test.

---

## ⚠️ Limitations

- Nationwide series only; the district tables in the PDFs are not used.
- Weather comes from a single location (Dhaka).
- Few reports exist for Aug 2024 to Dec 2025, so that period contributes no windows.
- Missing days of 1-3 are interpolated.

---

## 🚀 Quick Start

Run the app only (trained weights and cleaned data are included in the repository):

```bash
git clone https://github.com/scopion-tech925/dengue-forecaster.git
cd dengue-forecaster
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

Then open http://localhost:8501, choose a forecast date and view the 7-day forecast.

---

## 🧪 Reproduce everything

<details>
<summary><b>Step-by-step (click to expand)</b></summary>

```bash
# put the Zenodo zip in data/raw/
python src/inspect_data.py        # unzip
python src/extract_pdfs.py        # PDFs -> admissions (about 10-20 min, resumable)
python src/make_dataset.py        # add weather -> data/raw/bangladesh_daily.csv
python src/prepare.py             # daily table + window counts
python src/tune.py --trials 20    # Optuna + MLflow + final model
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000
python src/load_from_mlflow.py    # load the logged model and predict
streamlit run app/app.py
```

If the NASA weather download fails from Python, `make_dataset.py` prints a URL: open it in a browser, save the page into `data/interim/` under the file name shown, and run the script again.

</details>

---

## 📈 MLflow tracking

Experiment: `dengue-forecaster`

- `trial_N` runs: parameters, per-epoch train/validation loss, validation MAE/RMSE
- `best_final` run: best parameters, test metrics against the baseline, loss curve, weights, and the logged model
- `load_from_mlflow.py` loads the logged model back from MLflow and makes a live prediction

The MLflow database (`mlflow.db`) is local and not committed.

---

## 📁 Project structure

```
dengue-forecaster/
├── app/app.py                 Streamlit web app
├── src/
│   ├── common.py              windows, Dataset, model, training loop, metrics
│   ├── inspect_data.py        unzip and inspect the download
│   ├── extract_pdfs.py        PDFs -> daily admissions
│   ├── make_dataset.py        adds weather, writes bangladesh_daily.csv
│   ├── prepare.py             daily table + window check
│   ├── tune.py                Optuna + MLflow + final model
│   └── load_from_mlflow.py    load logged model and predict
├── models/                    best_model.pt, meta.json, loss_curve.png, best_run.json
├── data/processed/daily.csv   cleaned daily data used by the app
└── requirements.txt
```

---

## 🔄 Updating this repository

```bash
git status                        # see what changed
git add .                         # stage all changes
git commit -m "Describe the change"
git push                          # send to GitHub
git pull                          # bring GitHub changes to this computer
```

---

## 🙏 Acknowledgements

- Hossen, M. R. and Hossain, M. M. *Bangladesh Daily Dengue Surveillance and Meteorological Dataset (2019-2026)*. Zenodo. https://zenodo.org/records/24107126 (CC BY 4.0)
- NASA POWER project, daily meteorological data. https://power.larc.nasa.gov/
- Built with PyTorch, Optuna, MLflow, pandas, NumPy and Streamlit.

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=100&section=footer" alt="footer" />

</div>
