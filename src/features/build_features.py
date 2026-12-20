"""Leak-free feature engineering and chronological splitting utilities.

Leakage Contract
----------------
At row index ``t`` (closing date ``D_t``):
- Every feature column uses ONLY market information observed at or before close of ``D_t``.
- Every target column represents the future outcome observed at ``D_{t+1}`` (or ``D_{t+1..t+h}``).
- ``StandardScaler`` (or any transformer) is ALWAYS fit on the training split only.
- Walk-forward generators support an explicit ``purge_gap`` to prevent overlapping
  multi-step target leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ChronologicalSplit:
    """Immutable chronological train/validation/test boundary specification."""

    train_end_idx: int
    val_end_idx: int
    total_rows: int
    train_start_date: str
    train_end_date: str
    val_start_date: str
    val_end_date: str
    test_start_date: str
    test_end_date: str

    def as_dict(self) -> dict[str, int | str]:
        return {
            "total_rows": self.total_rows,
            "train_rows": self.train_end_idx,
            "val_rows": self.val_end_idx - self.train_end_idx,
            "test_rows": self.total_rows - self.val_end_idx,
            "train_start_date": self.train_start_date,
            "train_end_date": self.train_end_date,
            "val_start_date": self.val_start_date,
            "val_end_date": self.val_end_date,
            "test_start_date": self.test_start_date,
            "test_end_date": self.test_end_date,
        }


def compute_chronological_split(
    index: pd.DatetimeIndex,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> ChronologicalSplit:
    """Compute strict chronological 3-way split boundaries (no shuffling)."""
    if not index.is_monotonic_increasing:
        raise ValueError("DatetimeIndex must be monotonically increasing before splitting.")
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to strictly less than 1.0.")

    n = len(index)
    train_end = int(np.floor(n * train_frac))
    val_end = int(np.floor(n * (train_frac + val_frac)))
    if train_end < 1 or val_end <= train_end or val_end >= n:
        raise ValueError(f"Dataset too small ({n} rows) for requested split fractions.")

    return ChronologicalSplit(
        train_end_idx=train_end,
        val_end_idx=val_end,
        total_rows=n,
        train_start_date=index[0].strftime("%Y-%m-%d"),
        train_end_date=index[train_end - 1].strftime("%Y-%m-%d"),
        val_start_date=index[train_end].strftime("%Y-%m-%d"),
        val_end_date=index[val_end - 1].strftime("%Y-%m-%d"),
        test_start_date=index[val_end].strftime("%Y-%m-%d"),
        test_end_date=index[-1].strftime("%Y-%m-%d"),
    )


def walk_forward_indices(
    n_samples: int,
    initial_train_size: int,
    step_size: int = 63,
    horizon: int = 1,
    expanding: bool = True,
    window_size: int | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield chronological (train_idx, test_idx) pairs with optional horizon purge gap."""
    purge = max(horizon - 1, 0)
    pos = initial_train_size
    while pos + purge < n_samples:
        test_start = pos + purge
        test_end = min(test_start + step_size, n_samples)
        if test_start >= test_end:
            break
        if expanding or window_size is None:
            train_start = 0
        else:
            train_start = max(0, pos - window_size)
        yield np.arange(train_start, pos), np.arange(test_start, test_end)
        pos = test_end - purge


def _compute_rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute strictly backward-looking Wilder RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_feature_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Construct causal feature matrix and next-day return/volatility targets.

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        A DataFrame aligned so row ``t`` predicts ``target_date_1d`` (``t+1``)
        using features available strictly at close of ``t``, plus the ordered
        list of feature column names.
    """
    if not df.index.is_monotonic_increasing:
        raise ValueError("Input DataFrame index must be sorted chronologically.")

    out = pd.DataFrame(index=df.index)
    close = df["Close"].astype(float)
    open_p = df["Open"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    log_ret = df["log_ret"].astype(float)
    sq_ret = log_ret**2
    abs_ret = log_ret.abs()
    pk_var = df["parkinson_var"].astype(float)
    gk_var = df["garman_klass_var"].astype(float)

    feature_cols: list[str] = []

    def add(name: str, series: pd.Series) -> None:
        out[name] = series
        feature_cols.append(name)

    # 1. Lagged returns (strictly backward: ret_lag_0 is r_t, known at close of t)
    add("ret_lag_0", log_ret)
    for lag in (1, 2, 3, 4, 5, 10, 21):
        add(f"ret_lag_{lag}", log_ret.shift(lag))

    # 2. Trailing return statistics & momentum
    for win in (5, 10, 21, 63):
        add(f"ret_mean_{win}", log_ret.rolling(win, min_periods=win).mean())
        add(f"ret_std_{win}", log_ret.rolling(win, min_periods=win).std(ddof=1))

    add("roc_5", np.log(close / close.shift(5)))
    add("roc_21", np.log(close / close.shift(21)))
    add("roc_63", np.log(close / close.shift(63)))
    add("dist_sma_21", (close / close.rolling(21, min_periods=21).mean()) - 1.0)
    add("dist_sma_63", (close / close.rolling(63, min_periods=63).mean()) - 1.0)
    add("rsi_14", _compute_rsi_wilder(close, period=14))

    # 3. Trailing volatility & range-based variance features
    add("sq_ret_lag_0", sq_ret)
    add("sq_ret_lag_1", sq_ret.shift(1))
    add("abs_ret_lag_0", abs_ret)
    add("pk_var_lag_0", pk_var)
    add("gk_var_lag_0", gk_var)
    add("log_pk_var_lag_0", np.log(pk_var + 1e-10))
    add("log_gk_var_lag_0", np.log(gk_var + 1e-10))

    for win in (5, 10, 21, 63):
        rv = sq_ret.rolling(win, min_periods=win).mean()
        add(f"rv_{win}", rv)
        add(f"log_rv_{win}", np.log(rv + 1e-10))
        add(f"abs_ret_ma_{win}", abs_ret.rolling(win, min_periods=win).mean())

    add("pk_var_ma_5", pk_var.rolling(5, min_periods=5).mean())
    add("pk_var_ma_21", pk_var.rolling(21, min_periods=21).mean())
    add("gk_var_ma_5", gk_var.rolling(5, min_periods=5).mean())
    add("gk_var_ma_21", gk_var.rolling(21, min_periods=21).mean())

    # Short-to-long volatility term structure ratios
    add("vol_ratio_5_21", out["ret_std_5"] / (out["ret_std_21"] + 1e-10))
    add("vol_ratio_21_63", out["ret_std_21"] / (out["ret_std_63"] + 1e-10))

    # 4. Asymmetric / leverage & intraday bar features
    add("neg_ret_flag", (log_ret < 0).astype(float))
    neg_sq = np.where(log_ret < 0, sq_ret, 0.0)
    add("downside_rv_21", pd.Series(neg_sq, index=df.index).rolling(21, min_periods=21).mean())
    add("hl_range", np.log(np.maximum(high / low, 1.0)))
    add("oc_ret", np.log(close / open_p))

    # 5. Ex-ante calendar features (cyclical encoding)
    dow = df.index.dayofweek.astype(float)
    month = df.index.month.astype(float)
    add("dow_sin", np.sin(2.0 * np.pi * dow / 5.0))
    add("dow_cos", np.cos(2.0 * np.pi * dow / 5.0))
    add("month_sin", np.sin(2.0 * np.pi * month / 12.0))
    add("month_cos", np.cos(2.0 * np.pi * month / 12.0))

    # Targets strictly shifted forward (t predicts outcome at t+1)
    out["target_ret_1d"] = log_ret.shift(-1)
    out["target_var_1d"] = sq_ret.shift(-1)
    out["target_pk_var_1d"] = pk_var.shift(-1)
    out["target_vol_1d"] = np.sqrt(out["target_var_1d"])
    out["target_date_1d"] = pd.Series(df.index, index=df.index).shift(-1)

    # Drop leading rolling-window warmup rows and final row lacking t+1 target
    out = out.dropna().copy()
    out["target_date_1d"] = pd.to_datetime(out["target_date_1d"])
    return out, feature_cols


def fit_scale_splits(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Fit StandardScaler exclusively on X_train and transform all three splits."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_val_s, X_test_s, scaler
