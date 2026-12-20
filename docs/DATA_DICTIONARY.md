# Data Dictionary — NIFTY 50 (`^NSEI`)

> **Verification Status:** **Verified empirically on `2026-12-20T16:36:34Z`.** Raw snapshot `data/raw/nifty50_NSEI_1d_raw_20261220T163634Z.csv` (SHA-256 prefix `f5e110d7c5da`) was downloaded via `yfinance 1.9.0` and audited read-only.

---

## 1. Primary Data Source Investigation

| Attribute | Details |
| :--- | :--- |
| **Instrument** | NIFTY 50 Benchmark Equity Index (National Stock Exchange of India) |
| **Return Basis** | **Price Return Index (PRI)** — excludes reinvested dividends (NOT Total Return Index / TRI) |
| **Source** | Yahoo Finance, queried via Python package `yfinance` |
| **Ticker Symbol** | `^NSEI` |
| **Sampling Interval** | Daily (`1d`) |
| **Documented Start Date** | `2007-09-17` on Yahoo Finance (official NSE NIFTY 50 history begins earlier, in Nov 1995) |
| **Expected Columns** | `Date`, `Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume` (with `auto_adjust=False`) |
| **API Notes (`yfinance`)** | Recent versions default to `auto_adjust=True` and `multi_level_index=True`. `src/data/download_data.py` explicitly passes `auto_adjust=False` and `multi_level_index=False` (with defensive MultiIndex flattening) so raw OHLC and `Adj Close` are preserved consistently. |

### Empirical Audit Results (Snapshot `20261220T163634Z`)
- **Date range & rows:** `2007-09-17` to `2026-12-18` (**`4,724` raw daily observations**; `4,723` return observations after computing `t-1` log returns).
- **Columns present:** `Adj Close`, `Close`, `High`, `Low`, `Open`, `Volume` (zero missing canonical columns).
- **Missing observations:** `0` across all 6 columns (`0` rows with any `NaN`).
- **Duplicate dates & ordering:** `0` duplicate timestamps; strictly monotonically increasing.
- **Adjusted Close vs Close:** Identical across all observations (`check_adj_close_equals_close: true`), confirming `^NSEI` is reported as a Price Return Index.
- **OHLC integrity:** `0` inversions (`High < Low`), `0` bounds violations, `0` non-positive prices, `0` flat (`O=H=L=C`) bars.
- **Volume reliability:** **`1,333` zero-volume rows (`28.22%`)**, confirming Yahoo Finance `^NSEI` volume is unreliable; **excluded from primary forecasting models**.
- **Weekday calendar gaps:** `301` non-trading weekdays in span (includes official NSE holidays and any upstream Yahoo gaps — cross-check against NSE holiday calendars if event-level precision is required).
- **Extreme moves (`|simple_return| > 10%`, retained untouched):** `3` historically verified sessions: `2008-10-24` (`-12.20%`), `2009-05-18` (`+17.74%`), and `2020-03-23` (`-12.98%`).

---

## 2. Raw Schema (`data/raw/`)

Saved using `src/data/download_data.py` as unaltered CSV snapshots:

| Column | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `Date` | `datetime64` (ISO `YYYY-MM-DD` in CSV) | Trading date | Index date of the NSE trading session (check timezone normalization on download). |
| `Open` | `float64` | Index points | Opening level of the NIFTY 50 index for the session. |
| `High` | `float64` | Index points | Highest intraday index level recorded during the session. |
| `Low` | `float64` | Index points | Lowest intraday index level recorded during the session. |
| `Close` | `float64` | Index points | Closing index level recorded for the session. |
| `Adj Close` | `float64` | Index points | Adjusted close reported by Yahoo Finance (typically identical to `Close` for a price index; verify empirically). |
| `Volume` | `int64` / `float64` | Reported count | Unreliable / frequently `0` or missing for index tickers on Yahoo Finance, especially pre-2013. Do **not** use blindly in models without verification. |

---

## 3. Metadata Sidecar Schema (`*.metadata.json`)

Every raw CSV snapshot is paired with a JSON sidecar recording provenance and quality diagnostics:

| Field | Description |
| :--- | :--- |
| `source` | `"Yahoo Finance (via yfinance)"` |
| `ticker`, `interval` | Exact ticker and sampling interval requested |
| `requested_start`, `requested_end`, `auto_adjust` | Exact query parameters passed to `yfinance` |
| `retrieved_at_utc` | Exact ISO-8601 UTC timestamp when data was fetched |
| `raw_csv_filename` | Filename of the immutable raw CSV snapshot |
| `raw_csv_sha256` | SHA-256 hex digest verifying raw file integrity |
| `environment` | `python_version`, `pandas_version`, `yfinance_version` |
| `quality_report` | Output of `inspect_market_data(df)` (dates, missingness, duplicates, OHLC checks, volume checks, extreme moves) |

---

## 4. Planned Derived Variables (`data/processed/`, Phase 3)

All feature columns used to predict target at $t+h$ must use only information available at or before day $t$:

| Variable | Formula / Definition | Role | Leakage Guard |
| :--- | :--- | :--- | :--- |
| `simple_ret` | $(C_t - C_{t-1}) / C_{t-1}$ | Return series / diagnostic | Computed backward-looking only |
| `log_ret` | $\ln(C_t / C_{t-1})$ | Primary target & feature base | Shift target forward via `shift(-h)` strictly after split logic |
| `sq_log_ret` | $r_t^2$ | Variance proxy | Target proxy only at $t+h$ |
| `parkinson_var` | $\frac{1}{4\ln 2}(\ln(H_t/L_t))^2$ | Range-based variance proxy | Backward-looking / lagged |
| `garman_klass_var` | $\frac{1}{2}(\ln(H_t/L_t))^2 - (2\ln 2 - 1)(\ln(C_t/O_t))^2$ | Range-based variance proxy | Backward-looking / lagged |
| `rv_w` | Rolling window realized variance over past $w$ days | Feature / multi-day proxy | Strictly trailing window |
| `lag_k_ret` | $r_{t-k}$, $k \ge 1$ | Autoregressive feature | Positive lag only |
| `dow`, `month` | Day-of-week / month indicators | Calendar features | Known ex-ante |

---

## 5. Raw Data Preservation & Retrieval-Date Policy

1. **Append-only snapshots:** Each download creates a uniquely timestamped file `nifty50_NSEI_1d_raw_<YYYYMMDDTHHMMSSZ>.csv` plus its `.metadata.json`.
2. **No in-place edits:** Never edit, impute, drop rows, or save derived columns back into `data/raw/`.
3. **Overwrite protection:** `save_raw_snapshot()` raises `FileExistsError` if a matching snapshot exists unless `--overwrite` is explicitly requested.
4. **Checksum verification:** Downstream scripts reading `data/raw/` should record the CSV filename and verify `raw_csv_sha256` inside MLflow runs so every experiment is traceable to the exact raw bytes used.
5. **External backup:** Because raw downloaded files are `.gitignore`d by default to keep Git lightweight, archive the immutable raw snapshot(s) and sidecars in persistent project backup storage (or Git LFS / DVC if desired later).

---

## 6. Known Data Source Limitations & Alternatives

1. **Price Return vs. Total Return:** `^NSEI` excludes dividend reinvestment; long-horizon return levels underestimate total investor return compared to `NIFTY 50 TRI`.
2. **Truncated Pre-2007 History:** Yahoo Finance omits 1995–2007 daily data available from official NSE archives.
3. **Index Volume Reliability:** Yahoo Finance frequently reports `0` (or `NaN`) for `^NSEI` volume because benchmark indices are not directly traded instruments. Use NIFTY futures / ETF (`NIFTYBEES.NS`) or exchange cash-market turnover if volume features are needed in later phases.
4. **Holiday & Upstream Feed Gaps:** Yahoo Finance may lag on the most recent trading day or occasionally contain missing/stale bars, flat OHLC rows, or holiday mismatches relative to NSE India.
5. **Intraday Rolling Caps:** Intraday intervals (`1m`, `5m`, `1h`) are strictly truncated by Yahoo Finance rolling windows; this study therefore standardizes on daily (`1d`) data.
6. **Silent Upstream Revisions:** Yahoo Finance is an unofficial free feed and may retroactively revise historical records — mitigated by immutable timestamped snapshots and SHA-256 logging.
7. **Higher-Reliability Alternatives (Future Upgrade Path):**
   - Official NSE India / Nifty Indices historical archives (including **NIFTY 50 TRI**).
   - Licensed exchange data vendors or broker APIs (e.g., Kite Connect, TrueData, Global Datafeeds) for clean intraday data and verified volume.
