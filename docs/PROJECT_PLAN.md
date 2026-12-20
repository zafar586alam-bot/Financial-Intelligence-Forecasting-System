# Project Plan — Financial Intelligence & Forecasting System (NIFTY 50)

## 1. Research Objective

Build a transparent, reproducible, research-grade forecasting framework for the **NIFTY 50 (`^NSEI`)** daily equity index comparing four model families across two forecasting targets:

- **Target A — Returns:** One-step-ahead (and optionally multi-horizon $h \in \{1, 5, 20\}$) daily log returns $r_{t+h}$.
- **Target B — Volatility:** Conditional variance / realized volatility proxies $\sigma^2_{t+h}$ (e.g., squared log returns, rolling realized variance, and range-based estimators such as Parkinson / Garman-Klass).

Model families under comparison:
1. **Naive & Statistical Baselines:** Historical mean, zero-return / random walk, AR/MA/ARIMA.
2. **Financial Econometrics:** ARCH($q$), GARCH($p,q$), EGARCH, GJR-GARCH (Gaussian, Student-$t$, skewed-$t$ innovations).
3. **Machine Learning:** Regularized linear models (Ridge/Lasso/ElasticNet), Random Forest, XGBoost.
4. **Deep Learning (PyTorch):** LSTM, GRU, and optionally 1D-TCN or lightweight Transformer encoder (only if justified by sample size and baseline gaps).

---

## 2. Core Research & Engineering Principles

1. **Reproducibility:** Fixed seeds via `src.config.set_global_seed()`, environment lockfile (`requirements-lock.txt`), and MLflow run logging (parameters, git commit hash, dataset SHA-256, metrics, artifacts).
2. **Chronological Splitting:** Train $\to$ Validation $\to$ Test ordered strictly by time; no random shuffling.
3. **Leakage Prevention:**
   - All features at time $t$ must use information available at or before market close of day $t$ (`shift(1)` discipline for targets/labels).
   - Scalers, PCA/transforms, outlier thresholds, and imputation rules are fit on the **training fold only**.
   - Target engineering and label creation happen strictly after verifying monotonic timestamps.
4. **Raw Data Immutability:** `data/raw/` is write-once per snapshot with UTC retrieval timestamps and SHA-256 hashes.
5. **Statistical Honesty:** Report negative/null results transparently. Financial daily return predictability is empirically weak; volatility forecasting is typically where econometric and hybrid models show measurable skill.
6. **Modular Design:** Keep data retrieval, diagnostics, features, models, evaluation, and UI strictly decoupled.

---

## 3. Validation Strategy

- **Primary Holdout Split (Chronological):** Example starting scheme (to be finalized after inspecting exact raw date range in Phase 1):
  - **Train:** ~70% earliest history
  - **Validation:** ~15% middle period (hyperparameter tuning & early stopping only)
  - **Test (Locked Out-of-Sample):** ~15% most recent unseen history (touched only for final comparison)
- **Walk-Forward Cross-Validation (Secondary / Robustness):**
  - Expanding-window and rolling-window out-of-sample evaluation across distinct volatility regimes (e.g., 2008 GFC, 2020 COVID shock, low-volatility trends).
  - Include a **purge gap** equal to the forecast horizon $h$ when $h > 1$ to prevent overlapping target leakage.
- **Statistical Comparison:** Compare forecast errors against baselines using the **Diebold–Mariano (DM)** test (with Harvey–Leybourne–Newbold small-sample adjustment) alongside domain-appropriate loss functions (RMSE/MAE/Directional Accuracy for returns; QLIKE/MSE on variance proxy for volatility).

---

## 4. Phased Roadmap

| Phase | Scope | Key Deliverables | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Project Initialization | Folder tree, `src/config.py`, `src/data/download_data.py`, unit tests, docs, `requirements.txt`, `.gitignore` | **Complete** |
| **Phase 1** | Environment Setup & Raw Data Audit | Python 3.11/3.12 venv, locked deps, first `^NSEI` snapshot + `metadata.json`, cross-check against NSE holidays, `data/processed/` cleaning pipeline | Pending approval |
| **Phase 2** | EDA & Stylized Facts | `src/statistics/` diagnostics (ADF, KPSS, Ljung-Box, ARCH-LM, Jarque-Bera), ACF/PACF, fat-tail & clustering report | Not started |
| **Phase 3** | Leak-Free Feature Engineering | `src/features/` lagged returns, realized/range volatility, technical indicators, calendar flags, chronological split utilities, leakage unit tests | Not started |
| **Phase 4** | Statistical & Econometric Baselines | `src/econometrics/` Random Walk, Mean, ARIMA, ARCH, GARCH, GJR-GARCH, EGARCH logged to MLflow | Not started |
| **Phase 5** | Machine Learning Models | `src/models/` Ridge/ElasticNet, Random Forest, XGBoost with walk-forward tuning & SHAP/feature-importance checks | Not started |
| **Phase 6** | Deep Learning Models | `src/models/` PyTorch sequence Dataset/DataLoader (leak-free scaling), LSTM, GRU (+ optional hybrid GARCH-LSTM) with deterministic seeding & MLflow | Not started |
| **Phase 7** | Comparative Evaluation & Reporting | `src/evaluation/` unified metrics table, DM tests, regime breakdown, calibration/residual diagnostics, illustrative transaction-cost-aware strategy check | Not started |
| **Phase 8** | Interactive Dashboard & Final Report | `app/` Streamlit explorer displaying verified MLflow runs, forecasts, and diagnostic charts; final `reports/` research memo | Not started |

---

## 5. Experiment Tracking & Reproducibility Plan

- **Tracker:** Local MLflow tracking server pointing to `experiments/mlruns/` (`src.config.get_mlflow_tracking_uri()`).
- **Logged per run:**
  - Dataset raw filename & `raw_csv_sha256`
  - Date boundaries for train / val / test windows
  - Model family, library versions, hyperparameters, random seed
  - Out-of-sample metrics (returns and/or volatility) and residual diagnostic p-values
  - Saved predictions CSV (for unified DM tests and dashboard plotting) and model artifact (under `models/` or MLflow artifact store)

---

## 6. Key Risks & Mitigations

| Risk | Mitigation |
| :--- | :--- |
| Python 3.14 wheel incompatibility with PyTorch / XGBoost / MLflow / ARCH | Use a dedicated Python 3.11 or 3.12 virtual environment before installing packages. |
| Look-ahead bias / data leakage in rolling windows or scaling | Enforce explicit `shift()` conventions, fit scalers per training fold only, and add automated leakage unit tests in Phase 3. |
| Upstream `yfinance` gaps, silent revisions, or zero index volume | Preserve immutable SHA-256-stamped raw snapshots; exclude unreliable index `Volume` from primary models unless replaced by verified NSE futures/cash proxy. |
| Overfitting deep learning models on ~4,500–4,800 daily rows | Strong regularization (dropout, weight decay, early stopping), compact architectures, and strict comparison against simple statistical/GARCH baselines. |
| Misinterpreting Price Return Index as Total Return Index | Clearly label all results as **PRI (price-return)** unless `NIFTY 50 TRI` data is separately sourced from NSE Indices. |
| Yahoo Finance rate limits / API changes | Isolate retrieval in `download_data.py`; handle `auto_adjust` and `multi_level_index` explicitly; document official NSE archive fallback. |

---

## 7. Remaining Tasks Before Phase 1 Execution

1. Confirm approval of this initialized repository structure and documentation.
2. Confirm whether to install **Python 3.11 or 3.12** for the virtual environment.
3. Confirm whether to start exclusively with `^NSEI` (daily, `2007-09-17` to latest) or also add auxiliary exogenous series (e.g., India VIX `^INDIAVIX`, USD/INR `INR=X`, S&P 500 `^GSPC`) in a later phase — keeping `^NSEI` strictly primary for baseline comparability.
4. Approve running `src/data/download_data.py` to fetch the first immutable raw snapshot and inspect real empirical data quality metrics.
