"""Unit tests for data preparation, leak-free features, splits, and evaluation metrics.

All tests use small synthetic in-memory fixtures and make zero network calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.prepare_data import compute_returns_and_range_proxies
from src.evaluation.metrics import (
    backtest_directional_strategy,
    diebold_mariano_test,
    directional_accuracy,
    qlike_loss,
    r2_oos,
)
from src.features.build_features import (
    build_feature_dataset,
    compute_chronological_split,
    fit_scale_splits,
    walk_forward_indices,
)


def _make_synthetic_ohlcv(n: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2022-01-03", periods=n)
    rets = rng.normal(0.0004, 0.012, size=n)
    close = 15000.0 * np.exp(np.cumsum(rets))
    open_p = close * np.exp(rng.normal(0.0, 0.003, size=n))
    high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.001, 0.01, size=n))
    low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.001, 0.01, size=n))
    return pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close,
            "Volume": np.zeros(n, dtype=int),
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )


def test_compute_returns_and_range_proxies_handles_duplicates_and_volume() -> None:
    raw = _make_synthetic_ohlcv(40)
    raw = pd.concat([raw, raw.iloc[[5]]])  # introduce duplicate date
    proc, summary = compute_returns_and_range_proxies(raw)
    assert summary["dropped_duplicate_date_rows"] == 1
    assert summary["volume_reliable_for_modeling"] is False
    assert proc.index.is_monotonic_increasing
    assert (proc["parkinson_var"] >= 0.0).all()
    assert (proc["garman_klass_var"] >= 0.0).all()
    assert len(proc) == 39  # 40 unique minus first row with NaN return


def test_feature_builder_has_no_future_leakage() -> None:
    raw = _make_synthetic_ohlcv(160)
    proc_a, _ = compute_returns_and_range_proxies(raw)
    feat_a, feature_cols = build_feature_dataset(proc_a)

    # Perturb ONLY the last 5 trading days' prices drastically
    raw_b = raw.copy()
    raw_b.iloc[-5:, raw_b.columns.get_loc("Close")] *= 1.5
    raw_b.iloc[-5:, raw_b.columns.get_loc("High")] *= 1.6
    proc_b, _ = compute_returns_and_range_proxies(raw_b)
    feat_b, _ = build_feature_dataset(proc_b)

    # Features strictly before the perturbation date MUST be bit-for-bit identical!
    cutoff_date = raw.index[-6]
    sub_a = feat_a.loc[:cutoff_date, feature_cols]
    sub_b = feat_b.loc[:cutoff_date, feature_cols]
    pd.testing.assert_frame_equal(sub_a, sub_b)


def test_chronological_split_and_walk_forward_are_strictly_ordered() -> None:
    idx = pd.bdate_range("2020-01-01", periods=200)
    sp = compute_chronological_split(idx, train_frac=0.70, val_frac=0.15)
    assert sp.train_end_idx == 140
    assert sp.val_end_idx == 170
    assert sp.train_end_date < sp.val_start_date < sp.val_end_date < sp.test_start_date

    folds = list(walk_forward_indices(n_samples=200, initial_train_size=100, step_size=25, horizon=5))
    assert len(folds) > 0
    for tr, te in folds:
        # Purge gap of horizon - 1 = 4 indices strictly between train end and test start
        assert te[0] - tr[-1] >= 5


def test_scaler_fits_only_on_train() -> None:
    X_tr = np.array([[0.0, 1.0], [2.0, 3.0]])
    X_va = np.array([[100.0, 100.0]])
    X_te = np.array([[1000.0, 1000.0]])
    X_tr_s, _, _, scaler = fit_scale_splits(X_tr, X_va, X_te)
    assert np.allclose(scaler.mean_, [1.0, 2.0])
    assert np.allclose(X_tr_s.mean(axis=0), [0.0, 0.0])


def test_evaluation_metrics_and_dm_test() -> None:
    rng = np.random.default_rng(42)
    y_true = np.array([0.01, -0.02, 0.03, -0.01])
    y_pred = np.array([0.005, -0.01, 0.01, 0.005])
    y_bench = np.zeros_like(y_true)
    assert r2_oos(y_true, y_pred, y_bench) > 0.0
    assert directional_accuracy(y_true, y_pred) == pytest.approx(0.75)

    # QLIKE is minimized at exact match (0.0)
    v = np.array([0.0001, 0.0004, 0.0002])
    assert qlike_loss(v, v) == pytest.approx(0.0, abs=1e-10)
    assert qlike_loss(v, v * 2.0) > 0.0

    # DM test detects clearly lower loss
    loss_good = np.abs(rng.normal(1.0, 0.2, size=100))
    loss_bad = loss_good + 1.0
    dm = diebold_mariano_test(loss_good, loss_bad, h=1)
    assert dm["dm_stat"] < -5.0
    assert dm["p_value_two_sided"] < 1e-6

    bt = backtest_directional_strategy(y_true, y_pred, tc_bps_one_way=5.0)
    assert "annualized_sharpe" in bt and "max_drawdown_pct" in bt
