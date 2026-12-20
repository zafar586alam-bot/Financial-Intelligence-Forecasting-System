"""Streamlit Research Dashboard for the NIFTY 50 Financial Intelligence System.

Displays verified empirical diagnostics, unseen out-of-sample model comparison
tables, volatility/return forecast charts, and reproducibility metadata saved
by ``python -m src.run_pipeline``.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "nifty50_processed.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

st.set_page_config(
    page_title="NIFTY 50 Financial Intelligence System",
    page_icon="📈",
    layout="wide",
)

st.title("NIFTY 50 Financial Intelligence & Forecasting System")
st.caption("Research-grade comparison of statistical, econometric, machine learning, and deep learning models.")


@st.cache_data
def load_artifacts():
    summary = json.loads((REPORTS_DIR / "experiment_summary.json").read_text(encoding="utf-8"))
    eda = json.loads((REPORTS_DIR / "eda_diagnostics.json").read_text(encoding="utf-8"))
    ret_metrics = pd.read_csv(REPORTS_DIR / "return_model_comparison.csv")
    vol_metrics = pd.read_csv(REPORTS_DIR / "volatility_model_comparison.csv")
    ret_preds = pd.read_csv(REPORTS_DIR / "return_predictions_test.csv", parse_dates=["target_date"])
    vol_preds = pd.read_csv(REPORTS_DIR / "volatility_predictions_test.csv", parse_dates=["target_date"])
    processed = pd.read_csv(DATA_PROCESSED_PATH, index_col="Date", parse_dates=True)
    return summary, eda, ret_metrics, vol_metrics, ret_preds, vol_preds, processed


if not (REPORTS_DIR / "experiment_summary.json").exists():
    st.warning("No completed pipeline reports found. Run `python -m src.run_pipeline` first.")
    st.stop()

summary, eda, ret_metrics, vol_metrics, ret_preds, vol_preds, processed = load_artifacts()

# Sidebar provenance metadata
st.sidebar.header("Provenance & Reproducibility")
st.sidebar.markdown(f"**Raw Snapshot:** `{summary['source_raw_csv']}`")
st.sidebar.markdown(f"**Retrieved (UTC):** `{summary['source_retrieved_at_utc']}`")
st.sidebar.markdown(f"**SHA-256:** `{summary['source_raw_sha256'][:16]}…`")
st.sidebar.markdown(f"**Global Seed:** `{summary['seed']}`")
st.sidebar.markdown(f"**Features:** `{summary['feature_count']}` (strictly causal)")
st.sidebar.markdown("---")
sp = summary["split"]
st.sidebar.markdown(
    f"**Train:** {sp['train_start_date']} → {sp['train_end_date']} ({sp['train_rows']} rows)\n\n"
    f"**Val:** {sp['val_start_date']} → {sp['val_end_date']} ({sp['val_rows']} rows)\n\n"
    f"**Test (locked):** {sp['test_start_date']} → {sp['test_end_date']} ({sp['test_rows']} rows)"
)

tab_overview, tab_vol, tab_ret, tab_eda, tab_econ = st.tabs(
    ["Overview", "Volatility Forecasting", "Return Forecasting", "Stylized Facts & EDA", "Model Parameters"]
)

with tab_overview:
    best_vol = vol_metrics.iloc[0]
    best_ret = ret_metrics.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations", f"{eda['date_range']['n_obs']:,}")
    c2.metric("Annualized Vol", f"{eda['descriptive_stats_log_ret']['annualized_vol_approx']*100:.2f}%")
    c3.metric("Top Vol Model (QLIKE)", best_vol["model"], f"{best_vol['qlike_sq_ret']:.4f}")
    c4.metric("Top Return Model (RMSE)", best_ret["model"], f"{best_ret['rmse']*100:.4f}%")

    st.subheader("Project Notice")
    st.info(
        "`^NSEI` tracks the NIFTY 50 **Price Return Index (PRI)** excluding dividends. "
        "All metrics shown are strictly **out-of-sample on unseen test data** with zero shuffling "
        "and training-only scaling."
    )
    if (FIGURES_DIR / "04_model_comparison_bars.png").exists():
        st.image(str(FIGURES_DIR / "04_model_comparison_bars.png"), use_container_width=True)

with tab_vol:
    st.subheader("Out-of-Sample Volatility Forecast Comparison")
    st.dataframe(vol_metrics, use_container_width=True)

    available_vol_models = [c for c in vol_preds.columns if c not in ("target_date", "actual_sq_ret", "actual_pk_var")]
    selected_vol = st.multiselect(
        "Select volatility models to plot (annualized %)",
        options=available_vol_models,
        default=[m for m in ("GARCH_11_StudentT", "GJR_GARCH_11_StudentT", "XGBoost_Vol", "Hybrid_GARCH_LSTM_Vol") if m in available_vol_models],
    )
    plot_df = pd.DataFrame(index=vol_preds["target_date"])
    plot_df["Realized Parkinson Vol (%)"] = np.sqrt(np.maximum(vol_preds["actual_pk_var"], 0.0)) * np.sqrt(252) * 100.0
    for m in selected_vol:
        plot_df[m] = np.sqrt(np.maximum(vol_preds[m], 0.0)) * np.sqrt(252) * 100.0
    st.line_chart(plot_df)

    if (FIGURES_DIR / "05_xgb_vol_feature_importance.png").exists():
        st.image(str(FIGURES_DIR / "05_xgb_vol_feature_importance.png"), width=750)

with tab_ret:
    st.subheader("Out-of-Sample Return Forecast Comparison")
    st.dataframe(ret_metrics, use_container_width=True)
    st.caption(
        "Illustrative Long/Flat strategy uses 5 bps one-way transaction costs. "
        "Daily equity index returns exhibit very low signal-to-noise; evaluate R²_OOS and Diebold-Mariano p-values critically."
    )
    if (FIGURES_DIR / "07_illustrative_strategy_curves.png").exists():
        st.image(str(FIGURES_DIR / "07_illustrative_strategy_curves.png"), use_container_width=True)

with tab_eda:
    st.subheader("NIFTY 50 Stylized Facts & Diagnostic Tests")
    ds = eda["descriptive_stats_log_ret"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Skewness", f"{ds['skewness']:.3f}")
    c2.metric("Excess Kurtosis", f"{ds['excess_kurtosis']:.2f}")
    c3.metric("Jarque-Bera p-value", f"{eda['jarque_bera']['p_value']:.2e}")
    c4.metric("ARCH-LM(10) p-value", f"{eda['arch_lm_10']['lm_p_value']:.2e}")

    st.markdown("#### Stationarity Tests (ADF & KPSS)")
    stat_rows = [
        {
            "Series": s["series"],
            "ADF Stat": round(s["adf"]["statistic"], 4),
            "ADF p": s["adf"]["p_value"],
            "KPSS Stat": round(s["kpss"]["statistic"], 4),
            "KPSS p": s["kpss"]["p_value"],
        }
        for s in eda["stationarity"]
    ]
    st.dataframe(pd.DataFrame(stat_rows), use_container_width=True)

    st.markdown("#### Annual Calendar Breakdown")
    st.dataframe(pd.DataFrame(eda["yearly_summary"]), use_container_width=True)

    if (FIGURES_DIR / "01_price_and_returns.png").exists():
        st.image(str(FIGURES_DIR / "01_price_and_returns.png"), use_container_width=True)
    if (FIGURES_DIR / "02_stylized_facts.png").exists():
        st.image(str(FIGURES_DIR / "02_stylized_facts.png"), use_container_width=True)

with tab_econ:
    st.subheader("Econometric, ML & DL Hyperparameters / Training Curves")
    st.json(
        {
            "econometric_params": summary["econometric_params"],
            "arima_params": summary["arima_params"],
            "ml_params": summary["ml_params"],
            "dl_params": summary["dl_params"],
        }
    )
    if (FIGURES_DIR / "06_dl_learning_curves.png").exists():
        st.image(str(FIGURES_DIR / "06_dl_learning_curves.png"), use_container_width=True)
