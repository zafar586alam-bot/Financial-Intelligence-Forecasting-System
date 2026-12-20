"""Statistical time-series and financial econometric models (strictly causal).

All parameters are estimated strictly on the training slice ``[:train_end_idx]``.
Out-of-sample forecasts over validation and test periods are strictly causal
one-step-ahead conditional forecasts using only realized observations available
at or before day ``t``.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA

logger = logging.getLogger(__name__)


def forecast_return_baselines(
    log_ret_series: pd.Series,
    train_end_idx: int,
    val_end_idx: int,
) -> dict[str, dict[str, Any]]:
    """Run naive benchmarks (Zero/Random Walk, Expanding Mean) and BIC-selected ARIMA."""
    r = log_ret_series.astype(float).values
    n = len(r)
    results: dict[str, dict[str, Any]] = {}

    # 1. Zero Return (Random Walk on log prices)
    results["RandomWalk_Zero"] = {
        "family": "statistical",
        "params": {"model": "random_walk_zero"},
        "pred_val": np.zeros(val_end_idx - train_end_idx),
        "pred_test": np.zeros(n - val_end_idx),
    }

    # 2. Expanding Historical Mean (strictly causal)
    expanding_mean = pd.Series(r).expanding(min_periods=1).mean().shift(1).values
    results["ExpandingMean"] = {
        "family": "statistical",
        "params": {"model": "expanding_mean"},
        "pred_val": expanding_mean[train_end_idx:val_end_idx],
        "pred_test": expanding_mean[val_end_idx:],
    }

    # 3. BIC-selected ARIMA(p, 0, q) fit strictly on training returns
    train_r = r[:train_end_idx]
    best_bic = float("inf")
    best_order = (0, 0, 0)
    best_fit = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in (0, 1, 2):
            for q in (0, 1, 2):
                try:
                    fit = ARIMA(train_r, order=(p, 0, q)).fit()
                    if np.isfinite(fit.bic) and fit.bic < best_bic:
                        best_bic = float(fit.bic)
                        best_order = (p, 0, q)
                        best_fit = fit
                except Exception:
                    continue

    if best_fit is not None:
        # Apply fixed training-set parameters sequentially across full sample (no refitting on val/test)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full_applied = best_fit.apply(r, refit=False)
        # fittedvalues[t] is the one-step-ahead forecast for r[t] using r[:t]
        one_step_preds = np.asarray(full_applied.fittedvalues, dtype=float)
        resid_lb_p = float(acorr_ljungbox(best_fit.resid, lags=[10], return_df=True)["lb_pvalue"].iloc[0])
        results[f"ARIMA_{best_order[0]}{best_order[1]}{best_order[2]}"] = {
            "family": "statistical",
            "params": {
                "order": list(best_order),
                "train_bic": round(best_bic, 4),
                "train_aic": round(float(best_fit.aic), 4),
                "train_resid_lb10_pvalue": round(resid_lb_p, 6),
            },
            "pred_val": one_step_preds[train_end_idx:val_end_idx],
            "pred_test": one_step_preds[val_end_idx:],
        }

    return results


def _ewma_riskmetrics_variance(log_ret: np.ndarray, lam: float = 0.94, init_var: float | None = None) -> np.ndarray:
    """Compute strictly causal 1-step-ahead RiskMetrics EWMA conditional variance.

    ``var_pred[t]`` is the variance forecast for ``log_ret[t]`` using ``log_ret[:t]``.
    """
    n = len(log_ret)
    var_pred = np.empty(n, dtype=float)
    current_var = float(init_var if init_var is not None else np.var(log_ret[:21], ddof=1))
    var_pred[0] = current_var
    for t in range(1, n):
        current_var = lam * current_var + (1.0 - lam) * (log_ret[t - 1] ** 2)
        var_pred[t] = current_var
    return var_pred


def forecast_volatility_econometrics(
    log_ret_series: pd.Series,
    train_end_idx: int,
    val_end_idx: int,
) -> dict[str, dict[str, Any]]:
    """Fit and forecast classical volatility benchmarks and ARCH/GARCH family models.

    Parameters are estimated strictly on ``log_ret_series.iloc[:train_end_idx]``.
    Returns dictionary mapping model name to predictions in variance units
    (matching ``log_ret ** 2``) plus diagnostics and fitted parameter summaries.
    """
    r = log_ret_series.astype(float).values
    r_pct = r * 100.0  # Scale by 100 for numerical stability in arch MLE
    n = len(r)
    results: dict[str, dict[str, Any]] = {}

    # 1. Rolling 21-day realized variance (shifted so entry t uses r[t-21:t])
    rv21 = pd.Series(r**2).rolling(21, min_periods=21).mean().shift(1).values
    results["RollingRV_21"] = {
        "family": "statistical",
        "params": {"window": 21},
        "pred_val": rv21[train_end_idx:val_end_idx],
        "pred_test": rv21[val_end_idx:],
        "full_series": rv21,
    }

    # 2. RiskMetrics EWMA (lambda = 0.94), initialized strictly from training variance
    train_var = float(np.var(r[:train_end_idx], ddof=1))
    ewma_var = _ewma_riskmetrics_variance(r, lam=0.94, init_var=train_var)
    results["EWMA_RiskMetrics"] = {
        "family": "econometric",
        "params": {"lambda": 0.94, "init_var_train": train_var},
        "pred_val": ewma_var[train_end_idx:val_end_idx],
        "pred_test": ewma_var[val_end_idx:],
        "full_series": ewma_var,
    }

    # 3. ARCH / GARCH / GJR-GARCH / EGARCH models (fixed training-set MLE parameters)
    specs: list[tuple[str, dict[str, Any]]] = [
        ("ARCH_1_Normal", {"vol": "ARCH", "p": 1, "q": 0, "dist": "normal"}),
        ("GARCH_11_Normal", {"vol": "GARCH", "p": 1, "q": 1, "dist": "normal"}),
        ("GARCH_11_StudentT", {"vol": "GARCH", "p": 1, "q": 1, "dist": "t"}),
        ("GJR_GARCH_11_StudentT", {"vol": "GARCH", "p": 1, "o": 1, "q": 1, "dist": "t"}),
        ("EGARCH_11_StudentT", {"vol": "EGARCH", "p": 1, "o": 1, "q": 1, "dist": "t"}),
    ]

    # arch expects pandas Series with clean RangeIndex or DatetimeIndex
    r_pct_series = pd.Series(r_pct, index=np.arange(n))
    for name, cfg in specs:
        try:
            am = arch_model(
                r_pct_series,
                mean="Constant",
                rescale=False,
                **cfg,
            )
            res = am.fit(last_obs=train_end_idx, disp="off", show_warning=False)

            # Standardized residuals strictly on training sample
            std_resid_train = res.std_resid.iloc[:train_end_idx].dropna()
            lb_sq_p = float(acorr_ljungbox(std_resid_train**2, lags=[10], return_df=True)["lb_pvalue"].iloc[0])
            arch_p = float(het_arch(std_resid_train, nlags=10)[1])

            # 1-step-ahead conditional variance forecast for t using info at t-1.
            # Note: arch forecast indexed at row k produces forecast for k+1 ("h.1").
            fcast = res.forecast(horizon=1, start=0, reindex=False)
            h1_pct2 = fcast.variance["h.1"].values  # predicts t+1 at index t
            # Shift forward by 1 so aligned_var[t] predicts realized variance at t using info <= t-1
            aligned_var = np.full(n, np.nan, dtype=float)
            valid_len = min(len(h1_pct2), n - 1)
            aligned_var[1 : 1 + valid_len] = h1_pct2[:valid_len] / 10000.0
            aligned_var[0] = train_var

            # Numerical safety floor
            aligned_var = np.where(np.isfinite(aligned_var), np.maximum(aligned_var, 1e-10), train_var)

            params_dict = {k: round(float(v), 6) for k, v in res.params.items()}
            params_dict["train_aic"] = round(float(res.aic), 4)
            params_dict["train_bic"] = round(float(res.bic), 4)
            params_dict["train_std_resid_sq_lb10_p"] = round(lb_sq_p, 6)
            params_dict["train_std_resid_arch10_p"] = round(arch_p, 6)

            results[name] = {
                "family": "econometric",
                "params": params_dict,
                "pred_val": aligned_var[train_end_idx:val_end_idx],
                "pred_test": aligned_var[val_end_idx:],
                "full_series": aligned_var,
                "fitted_result": res,
            }
            logger.info("Fitted %s (train BIC=%.2f, resid ARCH-LM p=%.4f)", name, float(res.bic), arch_p)
        except Exception as exc:
            logger.warning("Failed to fit %s: %s", name, exc)

    return results
