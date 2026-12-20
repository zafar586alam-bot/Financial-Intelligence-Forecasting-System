"""Exploratory statistics, stylized facts, and diagnostic hypothesis tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, kpss

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", context="notebook")


def compute_descriptive_stats(returns: pd.Series, trading_days_per_year: int = 252) -> dict[str, float]:
    """Compute core distributional and annualized summary statistics."""
    r = returns.dropna().astype(float)
    mean = float(r.mean())
    std = float(r.std(ddof=1))
    return {
        "n_obs": int(len(r)),
        "mean_daily": mean,
        "std_daily": std,
        "annualized_mean_approx": mean * trading_days_per_year,
        "annualized_vol_approx": std * np.sqrt(trading_days_per_year),
        "skewness": float(stats.skew(r, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(r, fisher=True, bias=False)),
        "min": float(r.min()),
        "q01": float(r.quantile(0.01)),
        "q05": float(r.quantile(0.05)),
        "median": float(r.median()),
        "q95": float(r.quantile(0.95)),
        "q99": float(r.quantile(0.99)),
        "max": float(r.max()),
    }


def run_stationarity_tests(series: pd.Series, name: str, regression: str = "c") -> dict[str, Any]:
    """Run joint ADF (H0: unit root) and KPSS (H0: stationary) tests."""
    s = series.dropna().astype(float)
    adf_stat, adf_p, adf_lags, adf_nobs, adf_crit, _ = adfuller(s, regression=regression, autolag="AIC")
    kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(s, regression=regression, nlags="auto")

    return {
        "series": name,
        "regression": regression,
        "adf": {
            "statistic": float(adf_stat),
            "p_value": float(adf_p),
            "lags_used": int(adf_lags),
            "n_obs": int(adf_nobs),
            "critical_values": {k: float(v) for k, v in adf_crit.items()},
            "reject_unit_root_5pct": bool(adf_p < 0.05),
        },
        "kpss": {
            "statistic": float(kpss_stat),
            "p_value": float(kpss_p),
            "lags_used": int(kpss_lags),
            "critical_values": {k: float(v) for k, v in kpss_crit.items()},
            "reject_stationarity_5pct": bool(kpss_p < 0.05),
        },
    }


def run_stylized_facts_suite(df: pd.DataFrame) -> dict[str, Any]:
    """Execute the full statistical diagnostic suite on processed NIFTY 50 data."""
    close = df["Close"].dropna().astype(float)
    log_close = np.log(close)
    log_ret = df["log_ret"].dropna().astype(float)
    sq_ret = log_ret**2
    abs_ret = log_ret.abs()

    jb_stat, jb_p = stats.jarque_bera(log_ret)
    lags = [5, 10, 20, 40]

    lb_ret = acorr_ljungbox(log_ret, lags=lags, return_df=True)
    lb_sq = acorr_ljungbox(sq_ret, lags=lags, return_df=True)
    lb_abs = acorr_ljungbox(abs_ret, lags=lags, return_df=True)

    arch_lm_stat, arch_lm_p, arch_f_stat, arch_f_p = het_arch(log_ret, nlags=10)

    # Leverage / asymmetric volatility effect: corr(r_t, r_{t+k}^2)
    leverage_corrs = {
        f"lag_{k}": float(log_ret.corr(sq_ret.shift(-k)))
        for k in (1, 2, 5, 10, 21)
    }

    # Annual calendar return & volatility breakdown
    yearly = (
        df.assign(year=df.index.year)
        .groupby("year")["log_ret"]
        .agg(
            n_days="count",
            cum_log_ret="sum",
            ann_vol=lambda x: float(x.std(ddof=1) * np.sqrt(252)) if len(x) > 1 else np.nan,
            worst_day="min",
            best_day="max",
        )
    )
    yearly_records = [
        {
            "year": int(yr),
            "n_days": int(row["n_days"]),
            "cum_simple_ret_pct": round(float((np.exp(row["cum_log_ret"]) - 1.0) * 100.0), 2),
            "ann_vol_pct": round(float(row["ann_vol"] * 100.0), 2),
            "worst_day_pct": round(float(row["worst_day"] * 100.0), 2),
            "best_day_pct": round(float(row["best_day"] * 100.0), 2),
        }
        for yr, row in yearly.iterrows()
    ]

    return {
        "date_range": {
            "start": df.index.min().strftime("%Y-%m-%d"),
            "end": df.index.max().strftime("%Y-%m-%d"),
            "n_obs": int(len(df)),
        },
        "descriptive_stats_log_ret": compute_descriptive_stats(log_ret),
        "jarque_bera": {
            "statistic": float(jb_stat),
            "p_value": float(jb_p),
            "reject_normality_5pct": bool(jb_p < 0.05),
        },
        "stationarity": [
            run_stationarity_tests(close, "Close", regression="ct"),
            run_stationarity_tests(log_close, "log(Close)", regression="ct"),
            run_stationarity_tests(log_ret, "log_ret", regression="c"),
        ],
        "ljung_box": {
            "log_ret": {str(int(idx)): {"stat": float(r["lb_stat"]), "p_value": float(r["lb_pvalue"])} for idx, r in lb_ret.iterrows()},
            "sq_log_ret": {str(int(idx)): {"stat": float(r["lb_stat"]), "p_value": float(r["lb_pvalue"])} for idx, r in lb_sq.iterrows()},
            "abs_log_ret": {str(int(idx)): {"stat": float(r["lb_stat"]), "p_value": float(r["lb_pvalue"])} for idx, r in lb_abs.iterrows()},
        },
        "arch_lm_10": {
            "lm_stat": float(arch_lm_stat),
            "lm_p_value": float(arch_lm_p),
            "f_stat": float(arch_f_stat),
            "f_p_value": float(arch_f_p),
            "reject_homoskedasticity_5pct": bool(arch_lm_p < 0.05),
        },
        "leverage_effect_corr_r_t_with_sq_r_t_plus_k": leverage_corrs,
        "yearly_summary": yearly_records,
    }


def generate_eda_figures(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Generate clean, publication-grade EDA & stylized-facts plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    log_ret = df["log_ret"].dropna()
    rolling_vol_21 = log_ret.rolling(21).std(ddof=1) * np.sqrt(252) * 100.0

    # Figure 1: Price, Returns, Rolling Annualized Volatility
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(df.index, df["Close"], color="#1f4e79", linewidth=1.2)
    axes[0].set_title("NIFTY 50 (^NSEI) — Daily Closing Level (Price Return Index)")
    axes[0].set_ylabel("Index Points")

    axes[1].plot(df.index, log_ret * 100.0, color="#2e7d32", linewidth=0.6, alpha=0.85)
    axes[1].axhline(0.0, color="black", linewidth=0.7, alpha=0.5)
    axes[1].set_title("Daily Log Returns (%) — Volatility Clustering Visible")
    axes[1].set_ylabel("Log Return (%)")

    axes[2].plot(df.index, rolling_vol_21, color="#b71c1c", linewidth=1.1)
    axes[2].set_title("21-Day Rolling Annualized Volatility (%)")
    axes[2].set_ylabel("Annualized Vol (%)")
    axes[2].set_xlabel("Date")

    fig.tight_layout()
    fig1_path = figures_dir / "01_price_and_returns.png"
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)
    saved.append(fig1_path)

    # Figure 2: Stylized facts (histogram vs Normal, QQ-plot, ACF returns, ACF squared returns)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    r_pct = log_ret * 100.0
    x_grid = np.linspace(r_pct.quantile(0.001), r_pct.quantile(0.999), 400)
    axes[0, 0].hist(r_pct, bins=90, density=True, color="#4a90d9", alpha=0.65, label="Empirical")
    axes[0, 0].plot(x_grid, stats.norm.pdf(x_grid, r_pct.mean(), r_pct.std(ddof=1)), color="#d32f2f", lw=1.8, label="Normal fit")
    axes[0, 0].set_xlim(r_pct.quantile(0.001), r_pct.quantile(0.999))
    axes[0, 0].set_title("Return Distribution vs Gaussian (Fat Tails)")
    axes[0, 0].set_xlabel("Daily Log Return (%)")
    axes[0, 0].legend()

    stats.probplot(r_pct, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title("Normal Q-Q Plot of Daily Log Returns")

    plot_acf(log_ret, lags=30, zero=False, ax=axes[1, 0], alpha=0.05)
    axes[1, 0].set_title("ACF of Daily Log Returns (Weak Linear Dependence)")

    plot_acf(log_ret**2, lags=30, zero=False, ax=axes[1, 1], alpha=0.05)
    axes[1, 1].set_title("ACF of Squared Log Returns (Volatility Clustering)")

    fig.tight_layout()
    fig2_path = figures_dir / "02_stylized_facts.png"
    fig.savefig(fig2_path, dpi=150)
    plt.close(fig)
    saved.append(fig2_path)

    return saved


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    data_path = DATA_PROCESSED_DIR / "nifty50_processed.csv"
    df = pd.read_csv(data_path, index_col="Date", parse_dates=True)

    diagnostics = run_stylized_facts_suite(df)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = REPORTS_DIR / "eda_diagnostics.json"
    out_json.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    figs = generate_eda_figures(df, REPORTS_DIR / "figures")
    logger.info("Saved EDA diagnostics to %s and %d figures.", out_json, len(figs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
