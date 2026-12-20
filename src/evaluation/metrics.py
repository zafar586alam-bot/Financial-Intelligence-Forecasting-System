"""Unified out-of-sample evaluation metrics, DM tests, and illustrative backtest."""

from __future__ import annotations

import numpy as np
from scipy import stats


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_t - y_p)))


def r2_oos(y_true: np.ndarray, y_pred: np.ndarray, y_benchmark: np.ndarray) -> float:
    """Campbell & Thompson (2008) out-of-sample R^2 relative to a benchmark."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    y_b = np.asarray(y_benchmark, dtype=float)
    sse_model = float(np.sum((y_t - y_p) ** 2))
    sse_bench = float(np.sum((y_t - y_b) ** 2))
    if sse_bench == 0.0:
        return 0.0
    return float(1.0 - sse_model / sse_bench)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of forecasts matching the sign of realized returns (excludes exact zeros in pred)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = y_p != 0.0
    if not np.any(mask):
        return 0.5
    return float(np.mean(np.sign(y_t[mask]) == np.sign(y_p[mask])))


def qlike_loss(var_true: np.ndarray, var_pred: np.ndarray, eps: float = 1e-10) -> float:
    """Patton (2011) QLIKE loss for variance forecasts (strictly consistent under noisy proxies)."""
    v = np.maximum(np.asarray(var_true, dtype=float), eps)
    h = np.maximum(np.asarray(var_pred, dtype=float), eps)
    ratio = v / h
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def evaluate_return_forecasts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_benchmark: np.ndarray,
) -> dict[str, float]:
    """Compute unified out-of-sample return forecasting metrics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    corr = float(np.corrcoef(y_t, y_p)[0, 1]) if np.std(y_p) > 0 and np.std(y_t) > 0 else 0.0
    return {
        "rmse": rmse(y_t, y_p),
        "mae": mae(y_t, y_p),
        "r2_oos": r2_oos(y_t, y_p, y_benchmark),
        "directional_accuracy": directional_accuracy(y_t, y_p),
        "pred_true_corr": corr,
    }


def evaluate_volatility_forecasts(
    var_true_sq: np.ndarray,
    var_pred: np.ndarray,
    var_true_pk: np.ndarray | None = None,
    eps: float = 1e-10,
) -> dict[str, float]:
    """Compute unified out-of-sample variance/volatility metrics."""
    v_sq = np.maximum(np.asarray(var_true_sq, dtype=float), 0.0)
    h = np.maximum(np.asarray(var_pred, dtype=float), eps)
    metrics: dict[str, float] = {
        "qlike_sq_ret": qlike_loss(v_sq, h, eps=eps),
        "rmse_var_sq_ret": rmse(v_sq, h),
        "mae_var_sq_ret": mae(v_sq, h),
        "rmse_vol_sq_ret": rmse(np.sqrt(v_sq), np.sqrt(h)),
        "corr_var_sq_ret": float(np.corrcoef(v_sq, h)[0, 1]) if np.std(h) > 0 and np.std(v_sq) > 0 else 0.0,
    }
    if var_true_pk is not None:
        v_pk = np.maximum(np.asarray(var_true_pk, dtype=float), 0.0)
        metrics["qlike_parkinson"] = qlike_loss(v_pk, h, eps=eps)
        metrics["rmse_var_parkinson"] = rmse(v_pk, h)
        metrics["corr_var_parkinson"] = (
            float(np.corrcoef(v_pk, h)[0, 1]) if np.std(h) > 0 and np.std(v_pk) > 0 else 0.0
        )
    return metrics


def diebold_mariano_test(
    loss_model: np.ndarray,
    loss_benchmark: np.ndarray,
    h: int = 1,
    hln_correction: bool = True,
) -> dict[str, float]:
    """Diebold-Mariano test comparing model loss vs benchmark loss.

    Loss differential ``d_t = loss_model_t - loss_benchmark_t``.
    Negative DM statistic means the model has LOWER loss than the benchmark.
    """
    d = np.asarray(loss_model, dtype=float) - np.asarray(loss_benchmark, dtype=float)
    n = len(d)
    if n < 5:
        return {"dm_stat": float("nan"), "p_value_two_sided": float("nan"), "mean_loss_diff": float(np.mean(d))}

    d_mean = float(np.mean(d))
    d_centered = d - d_mean

    # Newey-West variance estimator up to lag h - 1
    gamma0 = float(np.dot(d_centered, d_centered) / n)
    var_d = gamma0
    for lag in range(1, max(h, 1)):
        gamma_k = float(np.dot(d_centered[lag:], d_centered[:-lag]) / n)
        weight = 1.0 - (lag / float(h))
        var_d += 2.0 * weight * gamma_k

    if var_d <= 0.0:
        return {"dm_stat": 0.0, "p_value_two_sided": 1.0, "mean_loss_diff": d_mean}

    dm_stat = d_mean / np.sqrt(var_d / n)
    if hln_correction:
        factor = np.sqrt((n + 1.0 - 2.0 * h + (h * (h - 1.0)) / n) / n)
        dm_stat *= factor
        p_val = float(2.0 * stats.t.sf(abs(dm_stat), df=n - 1))
    else:
        p_val = float(2.0 * stats.norm.sf(abs(dm_stat)))

    return {
        "dm_stat": float(dm_stat),
        "p_value_two_sided": p_val,
        "mean_loss_diff": d_mean,
    }


def backtest_directional_strategy(
    actual_log_ret: np.ndarray,
    pred_log_ret: np.ndarray,
    tc_bps_one_way: float = 5.0,
    allow_short: bool = False,
    trading_days: int = 252,
) -> dict[str, float]:
    """Illustrative out-of-sample directional strategy backtest with transaction costs.

    Position at close t is determined strictly by pred_log_ret[t] and earns actual_log_ret[t].
    """
    r = np.asarray(actual_log_ret, dtype=float)
    p = np.asarray(pred_log_ret, dtype=float)

    if allow_short:
        pos = np.where(p > 0.0, 1.0, np.where(p < 0.0, -1.0, 0.0))
    else:
        pos = np.where(p > 0.0, 1.0, 0.0)

    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    tc = turnover * (tc_bps_one_way / 10000.0)
    strat_ret = pos * r - tc

    cum_curve = np.exp(np.cumsum(strat_ret))
    running_max = np.maximum.accumulate(cum_curve)
    drawdown = (cum_curve / running_max) - 1.0

    std = float(np.std(strat_ret, ddof=1)) if len(strat_ret) > 1 else 0.0
    sharpe = float((np.mean(strat_ret) / std) * np.sqrt(trading_days)) if std > 0 else 0.0
    downside = strat_ret[strat_ret < 0.0]
    down_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
    sortino = float((np.mean(strat_ret) / down_std) * np.sqrt(trading_days)) if down_std > 0 else 0.0

    bh_curve = np.exp(np.cumsum(r))
    bh_std = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    bh_sharpe = float((np.mean(r) / bh_std) * np.sqrt(trading_days)) if bh_std > 0 else 0.0

    return {
        "total_return_pct": float((cum_curve[-1] - 1.0) * 100.0),
        "buy_hold_return_pct": float((bh_curve[-1] - 1.0) * 100.0),
        "annualized_sharpe": sharpe,
        "buy_hold_sharpe": bh_sharpe,
        "annualized_sortino": sortino,
        "max_drawdown_pct": float(np.min(drawdown) * 100.0),
        "avg_daily_turnover": float(np.mean(turnover)),
        "time_in_market_pct": float(np.mean(pos != 0.0) * 100.0),
        "tc_bps_one_way": float(tc_bps_one_way),
    }
