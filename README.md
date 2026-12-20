# Financial Intelligence & Forecasting System (NIFTY 50)

A research-grade, reproducible quantitative research repository for comparing **statistical time-series models**, **financial econometric volatility models**, **machine learning models**, and **deep learning architectures** on **NIFTY 50 (`^NSEI`)** daily return and volatility forecasting.

> **Project Status:** **Initialized — Phase 0 Complete.**
> No live dataset has been downloaded, no models have been trained, and no empirical results exist yet. All downstream modeling steps are gated on user approval and raw data auditing.

---

## Workspace Note

The repository specification refers to `financial-intelligence-project/`. The active workspace on disk is:

`C:\Users\pc\OneDrive\Desktop\financial intelligence project`

The structure has been initialized directly inside this workspace directory (without nesting a duplicate folder).

---

## Project Architecture

```text
financial intelligence project/
├── data/
│   ├── raw/                  # Immutable raw market data snapshots + metadata JSON sidecars
│   └── processed/            # Derived, versioned, leak-free modeling datasets
├── notebooks/                # Focused research notebooks (added per phase, no placeholders)
├── src/
│   ├── config.py             # Canonical paths, defaults, global seeding, MLflow URI helper
│   ├── data/
│   │   └── download_data.py  # Isolated yfinance retrieval & read-only quality audit script
│   ├── statistics/           # Planned: stylized facts, stationarity & diagnostic tests
│   ├── features/             # Planned: strictly lagged feature & target builders
│   ├── econometrics/         # Planned: ARIMA, ARCH, GARCH, EGARCH, GJR-GARCH
│   ├── models/               # Planned: sklearn, XGBoost, PyTorch LSTM/GRU/TCN models
│   └── evaluation/           # Planned: chronological splits, DM test, QLIKE, backtest utils
├── experiments/              # Local MLflow tracking store (experiments/mlruns/)
├── models/                   # Serialized trained model artifacts (untracked in Git)
├── app/                      # Planned: Streamlit interactive research dashboard
├── reports/                  # Generated audit summaries, figures, and benchmark tables
├── tests/
│   └── test_download_data.py # Unit tests for normalization, validation & snapshot safety
├── docs/
│   ├── PROJECT_PLAN.md
│   ├── MATHEMATICAL_FOUNDATIONS.md
│   └── DATA_DICTIONARY.md
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Documentation Index

- **[docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md)** — Phased roadmap, chronological validation strategy, anti-leakage controls, and remaining tasks.
- **[docs/MATHEMATICAL_FOUNDATIONS.md](docs/MATHEMATICAL_FOUNDATIONS.md)** — Mathematical formulations for returns, diagnostics, ARIMA, ARCH/GARCH family, ML, DL, and evaluation metrics.
- **[docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md)** — `^NSEI` schema, upstream investigation findings, raw preservation policy, retrieval-date logging, and known data limitations.

---

## Environment Setup

> **Python Version Recommendation:** The current machine's system Python detected during initialization is **Python 3.14.0** (with only `pip 25.2` installed). For maximum binary wheel compatibility across `torch`, `xgboost`, `arch`, `statsmodels`, and `mlflow`, create an isolated virtual environment using **Python 3.11 or 3.12** before installing dependencies.

```powershell
# Example using Python 3.12 once installed
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Record exact resolved dependency versions for reproducibility
python -m pip freeze > requirements-lock.txt
```

---

## Data Retrieval (Separate From Model Training)

Raw data acquisition is intentionally isolated in `src/data/download_data.py` with zero modeling imports:

```powershell
# Preview and print a read-only data quality report without writing files
python -m src.data.download_data --ticker "^NSEI" --start 2007-09-17 --dry-run --print-report

# Download an immutable raw CSV snapshot + metadata/checksum JSON sidecar into data/raw/
python -m src.data.download_data --ticker "^NSEI" --start 2007-09-17 --print-report
```

Every saved snapshot includes:
1. `nifty50_NSEI_1d_raw_<YYYYMMDDTHHMMSSZ>.csv` — unaltered Yahoo Finance output (no imputation, no row dropping, no forward-filling).
2. `nifty50_NSEI_1d_raw_<YYYYMMDDTHHMMSSZ>.metadata.json` — retrieval timestamp (UTC), request parameters, library versions (`python`, `pandas`, `yfinance`), SHA-256 checksum, and automated data quality diagnostics.

By default, the script refuses to overwrite an existing snapshot with the same timestamp.

---

## Running Unit Tests

Once dependencies (`pandas`, `pytest`) are installed:

```powershell
pytest -v
```

`tests/test_download_data.py` uses small in-memory synthetic fixtures and temporary directories only; it makes no network calls and never touches `data/raw/`.

---

## Reproducibility & Research Principles

1. **Reproducible experiments** — centralized seed management (`src.config.set_global_seed`), pinned/locked dependencies (`requirements-lock.txt`), and MLflow tracking under `experiments/mlruns/`.
2. **Chronological splitting only** — random K-fold shuffling is prohibited for time-series evaluation.
3. **Strict leakage prevention** — scalers, imputers, lag windows, and feature selectors are fit strictly inside each training window.
4. **Immutable raw data** — `data/raw/` is append-only with UTC retrieval timestamps and SHA-256 checksums.
5. **Baseline-first discipline** — every ML/DL model must be benchmarked against simple statistical and econometric baselines (Random Walk / Historical Mean, ARIMA, GARCH family) on identical unseen out-of-sample periods.
6. **Evidence-based claims** — no model is declared successful without rigorous out-of-sample testing and statistical comparison.
