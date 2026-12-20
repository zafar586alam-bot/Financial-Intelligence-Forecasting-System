"""End-to-end reproducible forecasting pipeline with MLflow tracking.

Strictly enforces:
- Verified raw snapshot provenance (SHA-256)
- Identical chronological train/val/test target dates across all model families
- Fixed training-only parameter estimation and feature scaling
- MLflow logging of parameters, metrics, artifacts, and model weights
- Diebold-Mariano statistical comparison against baselines
- Zero fabricated numbers: every metric is computed from real unseen out-of-sample data
"""

from __future__ import annotations

import json
import logging
import platform
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from src.config import (
    DATA_PROCESSED_DIR,
    DEFAULT_SEED,
    MLFLOW_ARTIFACTS_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    get_mlflow_tracking_uri,
    set_global_seed,
)
from src.econometrics.models import forecast_return_baselines, forecast_volatility_econometrics
from src.evaluation.metrics import (
    backtest_directional_strategy,
    diebold_mariano_test,
    evaluate_return_forecasts,
    evaluate_volatility_forecasts,
    qlike_loss,
)
from src.features.build_features import build_feature_dataset, compute_chronological_split
from src.models.dl_models import train_dl_return_models, train_dl_volatility_models
from src.models.ml_models import train_ml_return_models, train_ml_volatility_models
from src.statistics.diagnostics import generate_eda_figures, run_stylized_facts_suite

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", context="notebook")


def _log_mlflow_run(
    experiment_name: str,
    run_name: str,
    task: str,
    family: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    raw_sha256: str,
    split_dict: dict[str, Any],
    pred_artifact_path: Path | None = None,
) -> str:
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        MLFLOW_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(experiment_name, artifact_location=MLFLOW_ARTIFACTS_DIR.resolve().as_uri())
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("task", task)
        mlflow.set_tag("model_family", family)
        mlflow.set_tag("raw_csv_sha256", raw_sha256)
        mlflow.set_tag("python_version", platform.python_version())
        sanitized_params = {
            re.sub(r"[^A-Za-z0-9_\-. /]", "_", str(k)): str(v) for k, v in params.items()
        }
        mlflow.log_params(sanitized_params)
        mlflow.log_param("train_end_date", split_dict["train_end_date"])
        mlflow.log_param("val_end_date", split_dict["val_end_date"])
        mlflow.log_param("test_end_date", split_dict["test_end_date"])
        mlflow.log_param("seed", DEFAULT_SEED)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if np.isfinite(v)})
        if pred_artifact_path and pred_artifact_path.exists():
            mlflow.log_artifact(str(pred_artifact_path))
        return run.info.run_id


def _generate_comparison_figures(
    ret_metrics_df: pd.DataFrame,
    vol_metrics_df: pd.DataFrame,
    vol_preds_df: pd.DataFrame,
    ret_preds_df: pd.DataFrame,
    feature_importance_xgb_vol: dict[str, float] | None,
    dl_histories: dict[str, list[dict[str, float]]],
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    test_dates = pd.to_datetime(vol_preds_df["target_date"])

    # Figure 3: Out-of-sample Volatility Forecast Comparison (annualized vol %)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    realized_proxy = np.sqrt(np.maximum(vol_preds_df["actual_pk_var"].values, 0.0)) * np.sqrt(252) * 100.0
    ax.plot(test_dates, realized_proxy, color="#9e9e9e", alpha=0.55, linewidth=0.9, label="Realized Parkinson Vol (ann. %)")

    candidates = [
        ("GARCH_11_StudentT", "#1f4e79"),
        ("GJR_GARCH_11_StudentT", "#00897b"),
        ("XGBoost_Vol", "#e65100"),
        ("Hybrid_GARCH_LSTM_Vol", "#6a1b9a"),
        ("LSTM_Vol_QLIKE", "#c62828"),
    ]
    for col, color in candidates:
        if col in vol_preds_df.columns:
            ann_vol = np.sqrt(np.maximum(vol_preds_df[col].values, 0.0)) * np.sqrt(252) * 100.0
            ax.plot(test_dates, ann_vol, color=color, linewidth=1.3, alpha=0.9, label=col)

    ax.set_title("Unseen Out-of-Sample NIFTY 50 Volatility Forecasts (Annualized %)")
    ax.set_ylabel("Annualized Volatility (%)")
    ax.set_xlabel("Target Trading Date")
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(figures_dir / "03_volatility_forecasts_oos.png", dpi=150)
    plt.close(fig)

    # Figure 4: Model Metric Bar Charts (QLIKE for Vol, RMSE & DA for Returns)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    v_plot = vol_metrics_df.sort_values("qlike_sq_ret", ascending=True)
    axes[0].barh(v_plot["model"], v_plot["qlike_sq_ret"], color="#1565c0", alpha=0.85)
    axes[0].invert_yaxis()
    axes[0].set_title("Volatility: Test QLIKE Loss (lower is better)")
    axes[0].set_xlabel("QLIKE (vs realized r²)")

    r_plot = ret_metrics_df.sort_values("rmse", ascending=True)
    axes[1].barh(r_plot["model"], r_plot["rmse"] * 100.0, color="#2e7d32", alpha=0.85)
    axes[1].invert_yaxis()
    axes[1].set_title("Returns: Test RMSE in bps×100 / % (lower is better)")
    axes[1].set_xlabel("RMSE (log return %)")

    fig.tight_layout()
    fig.savefig(figures_dir / "04_model_comparison_bars.png", dpi=150)
    plt.close(fig)

    # Figure 5: Top Feature Importances (XGBoost Volatility)
    if feature_importance_xgb_vol:
        top_items = sorted(feature_importance_xgb_vol.items(), key=lambda x: x[1], reverse=True)[:15]
        names = [k for k, _ in top_items][::-1]
        vals = [v for _, v in top_items][::-1]
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.barh(names, vals, color="#ef6c00", alpha=0.85)
        ax.set_title("Top 15 Feature Importances — XGBoost Volatility Model (Gain)")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(figures_dir / "05_xgb_vol_feature_importance.png", dpi=150)
        plt.close(fig)

    # Figure 6: Deep Learning Validation Curves
    if dl_histories:
        n_plots = len(dl_histories)
        ncols = min(n_plots, 3)
        nrows = int(np.ceil(n_plots / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.6 * nrows))
        axes_arr = np.atleast_1d(axes).ravel()
        for ax, (name, hist) in zip(axes_arr, dl_histories.items()):
            ep = [h["epoch"] for h in hist]
            tr = [h["train_loss"] for h in hist]
            va = [h["val_loss"] for h in hist]
            ax.plot(ep, tr, label="Train", color="#1976d2")
            ax.plot(ep, va, label="Val", color="#d32f2f")
            ax.set_title(name, fontsize=10)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend(fontsize=8)
        for ax in axes_arr[len(dl_histories) :]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(figures_dir / "06_dl_learning_curves.png", dpi=150)
        plt.close(fig)

    # Figure 7: Cumulative Return vs Best ML/DL Return Strategy (Illustrative, 5 bps TC)
    r_actual = ret_preds_df["actual_ret"].values
    dates_r = pd.to_datetime(ret_preds_df["target_date"])
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(dates_r, (np.exp(np.cumsum(r_actual)) - 1.0) * 100.0, color="black", lw=1.6, label="Buy & Hold NIFTY 50")
    for col, color in (("XGBoost", "#e65100"), ("Ridge", "#1565c0"), ("LSTM_Return", "#6a1b9a")):
        if col in ret_preds_df.columns:
            p = ret_preds_df[col].values
            pos = np.where(p > 0.0, 1.0, 0.0)
            turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
            strat = pos * r_actual - turnover * (5.0 / 10000.0)
            ax.plot(dates_r, (np.exp(np.cumsum(strat)) - 1.0) * 100.0, color=color, lw=1.2, alpha=0.9, label=f"{col} (Long/Flat, 5bps TC)")
    ax.set_title("Illustrative Out-of-Sample Cumulative Return (Net of 5 bps One-Way TC)")
    ax.set_ylabel("Cumulative Return (%)")
    ax.set_xlabel("Target Trading Date")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(figures_dir / "07_illustrative_strategy_curves.png", dpi=150)
    plt.close(fig)


def run_full_pipeline() -> dict[str, Any]:
    """Execute EDA, econometrics, ML, DL, evaluation, MLflow logging, and reporting."""
    set_global_seed(DEFAULT_SEED)
    mlflow.set_tracking_uri(get_mlflow_tracking_uri())

    processed_csv = DATA_PROCESSED_DIR / "nifty50_processed.csv"
    processed_meta_path = DATA_PROCESSED_DIR / "nifty50_processed.metadata.json"
    processed_meta = json.loads(processed_meta_path.read_text(encoding="utf-8"))
    raw_sha = processed_meta["source_raw_sha256"]

    df = pd.read_csv(processed_csv, index_col="Date", parse_dates=True)
    df = df.sort_index()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    figures_dir = REPORTS_DIR / "figures"

    # 1. EDA & Stylized Facts
    logger.info("Running Phase 2: EDA & stylized facts diagnostics...")
    eda_diagnostics = run_stylized_facts_suite(df)
    (REPORTS_DIR / "eda_diagnostics.json").write_text(json.dumps(eda_diagnostics, indent=2), encoding="utf-8")
    generate_eda_figures(df, figures_dir)

    # 2. Leak-free Features & Unified Chronological Split
    logger.info("Running Phase 3: Building causal feature matrix & chronological split...")
    feat_df, feature_cols = build_feature_dataset(df)
    split = compute_chronological_split(feat_df.index, train_frac=0.70, val_frac=0.15)
    split_dict = split.as_dict()

    # Exact target-date alignment with processed_df for econometric models
    val_target_dates = pd.DatetimeIndex(feat_df["target_date_1d"].iloc[split.train_end_idx : split.val_end_idx])
    test_target_dates = pd.DatetimeIndex(feat_df["target_date_1d"].iloc[split.val_end_idx :])
    all_target_dates = pd.DatetimeIndex(feat_df["target_date_1d"])

    proc_train_end_idx = int(df.index.get_loc(val_target_dates[0]))
    proc_val_end_idx = int(df.index.get_loc(test_target_dates[0]))

    logger.info("Split summary: %s", json.dumps(split_dict))
    logger.info(
        "Econometric aligned indices: train_end=%s (%s), val_end=%s (%s)",
        proc_train_end_idx,
        df.index[proc_train_end_idx - 1].strftime("%Y-%m-%d"),
        proc_val_end_idx,
        df.index[proc_val_end_idx - 1].strftime("%Y-%m-%d"),
    )

    X_full = feat_df[feature_cols].values.astype(float)
    y_ret_full = feat_df["target_ret_1d"].values.astype(float)
    y_var_sq_full = feat_df["target_var_1d"].values.astype(float)
    y_var_pk_full = feat_df["target_pk_var_1d"].values.astype(float)

    X_train, X_val, X_test = X_full[: split.train_end_idx], X_full[split.train_end_idx : split.val_end_idx], X_full[split.val_end_idx :]
    y_ret_tr, y_ret_va, y_ret_te = y_ret_full[: split.train_end_idx], y_ret_full[split.train_end_idx : split.val_end_idx], y_ret_full[split.val_end_idx :]
    y_var_sq_tr, y_var_sq_va, y_var_sq_te = (
        y_var_sq_full[: split.train_end_idx],
        y_var_sq_full[split.train_end_idx : split.val_end_idx],
        y_var_sq_full[split.val_end_idx :],
    )
    y_var_pk_tr = y_var_pk_full[: split.train_end_idx]
    y_var_pk_te = y_var_pk_full[split.val_end_idx :]

    # 3. Statistical & Econometric Models
    logger.info("Running Phase 4: Statistical & econometric models...")
    econ_ret_models = forecast_return_baselines(df["log_ret"], proc_train_end_idx, proc_val_end_idx)
    # Trim econometric predictions to exact shared test/val target dates
    for name, res in econ_ret_models.items():
        # Match exact length: df runs through test_target_dates[-1]
        val_series = pd.Series(res["pred_val"], index=df.index[proc_train_end_idx:proc_val_end_idx])
        test_series = pd.Series(res["pred_test"], index=df.index[proc_val_end_idx:])
        res["pred_val"] = val_series.reindex(val_target_dates).values
        res["pred_test"] = test_series.reindex(test_target_dates).values

    econ_vol_models = forecast_volatility_econometrics(df["log_ret"], proc_train_end_idx, proc_val_end_idx)
    garch_log_var_aligned: np.ndarray | None = None
    for name, res in econ_vol_models.items():
        full_s = pd.Series(res["full_series"], index=df.index)
        res["pred_val"] = full_s.reindex(val_target_dates).values
        res["pred_test"] = full_s.reindex(test_target_dates).values
        if name == "GARCH_11_StudentT":
            garch_log_var_aligned = np.log(np.maximum(full_s.reindex(all_target_dates).values, 1e-10))

    # 4. Machine Learning Models
    logger.info("Running Phase 5: Machine learning models...")
    ml_ret_models = train_ml_return_models(X_train, y_ret_tr, X_val, y_ret_va, X_test, feature_cols, seed=DEFAULT_SEED)
    ml_vol_models = train_ml_volatility_models(
        X_train, y_var_sq_tr, y_var_pk_tr, X_val, y_var_sq_va, X_test, feature_cols, seed=DEFAULT_SEED
    )

    # Save best serialized ML models cleanly
    joblib.dump(ml_ret_models["XGBoost"]["model"], MODELS_DIR / "xgb_return.joblib")
    joblib.dump(ml_vol_models["XGBoost_Vol"]["model"], MODELS_DIR / "xgb_volatility.joblib")
    joblib.dump(ml_vol_models["RandomForest_Vol"]["model"], MODELS_DIR / "rf_volatility.joblib")

    # 5. Deep Learning Models (PyTorch)
    logger.info("Running Phase 6: PyTorch deep learning models...")
    dl_ret_models = train_dl_return_models(X_full, y_ret_full, split.train_end_idx, split.val_end_idx, seed=DEFAULT_SEED)
    dl_vol_models = train_dl_volatility_models(
        X_full,
        y_var_sq_full,
        split.train_end_idx,
        split.val_end_idx,
        garch_log_var_feature=garch_log_var_aligned,
        seed=DEFAULT_SEED,
    )

    dl_histories: dict[str, list[dict[str, float]]] = {}
    for name, res in {**dl_ret_models, **dl_vol_models}.items():
        dl_histories[name] = res["history"]
        torch.save(res["state_dict"], MODELS_DIR / f"{name.lower()}.pt")

    # 6. Unified Evaluation, DM Tests, and MLflow Logging
    logger.info("Running Phase 7: Unified evaluation & MLflow logging...")
    all_ret_models = {**econ_ret_models, **ml_ret_models, **dl_ret_models}
    all_vol_models = {**econ_vol_models, **ml_vol_models, **dl_vol_models}

    bench_ret = all_ret_models["ExpandingMean"]["pred_test"]
    bench_ret_se = (y_ret_te - bench_ret) ** 2

    ret_preds_df = pd.DataFrame({"target_date": test_target_dates.strftime("%Y-%m-%d"), "actual_ret": y_ret_te})
    ret_rows: list[dict[str, Any]] = []
    for name, res in all_ret_models.items():
        preds_te = np.asarray(res["pred_test"], dtype=float)
        ret_preds_df[name] = preds_te
        metrics = evaluate_return_forecasts(y_ret_te, preds_te, bench_ret)
        dm = diebold_mariano_test((y_ret_te - preds_te) ** 2, bench_ret_se, h=1)
        bt = backtest_directional_strategy(y_ret_te, preds_te, tc_bps_one_way=5.0, allow_short=False)
        row = {
            "model": name,
            "family": res["family"],
            **metrics,
            "dm_vs_expmean_stat": dm["dm_stat"],
            "dm_vs_expmean_p": dm["p_value_two_sided"],
            "strat_ret_pct_5bps": bt["total_return_pct"],
            "strat_sharpe_5bps": bt["annualized_sharpe"],
            "strat_max_dd_pct": bt["max_drawdown_pct"],
            "bh_ret_pct": bt["buy_hold_return_pct"],
            "bh_sharpe": bt["buy_hold_sharpe"],
        }
        ret_rows.append(row)
        _log_mlflow_run(
            experiment_name="NIFTY50_Return_Forecasting",
            run_name=name,
            task="return",
            family=res["family"],
            params=res["params"],
            metrics={**metrics, "dm_vs_expmean_stat": dm["dm_stat"], "dm_vs_expmean_p": dm["p_value_two_sided"]},
            raw_sha256=raw_sha,
            split_dict=split_dict,
        )

    ret_metrics_df = pd.DataFrame(ret_rows).sort_values("rmse", ascending=True).reset_index(drop=True)

    # Volatility evaluation against GARCH_11_StudentT (or RollingRV_21 fallback)
    vol_bench_name = "GARCH_11_StudentT" if "GARCH_11_StudentT" in all_vol_models else "RollingRV_21"
    vol_bench_pred = np.asarray(all_vol_models[vol_bench_name]["pred_test"], dtype=float)
    eps = 1e-10
    bench_qlike_vec = (np.maximum(y_var_sq_te, eps) / np.maximum(vol_bench_pred, eps)) - np.log(
        np.maximum(y_var_sq_te, eps) / np.maximum(vol_bench_pred, eps)
    ) - 1.0

    vol_preds_df = pd.DataFrame(
        {
            "target_date": test_target_dates.strftime("%Y-%m-%d"),
            "actual_sq_ret": y_var_sq_te,
            "actual_pk_var": y_var_pk_te,
        }
    )
    vol_rows: list[dict[str, Any]] = []
    for name, res in all_vol_models.items():
        preds_te = np.maximum(np.asarray(res["pred_test"], dtype=float), eps)
        vol_preds_df[name] = preds_te
        metrics = evaluate_volatility_forecasts(y_var_sq_te, preds_te, var_true_pk=y_var_pk_te, eps=eps)
        model_qlike_vec = (np.maximum(y_var_sq_te, eps) / preds_te) - np.log(np.maximum(y_var_sq_te, eps) / preds_te) - 1.0
        dm = diebold_mariano_test(model_qlike_vec, bench_qlike_vec, h=1)
        row = {
            "model": name,
            "family": res["family"],
            **metrics,
            f"dm_qlike_vs_{vol_bench_name}_stat": dm["dm_stat"],
            f"dm_qlike_vs_{vol_bench_name}_p": dm["p_value_two_sided"],
        }
        vol_rows.append(row)
        _log_mlflow_run(
            experiment_name="NIFTY50_Volatility_Forecasting",
            run_name=name,
            task="volatility",
            family=res["family"],
            params=res["params"],
            metrics={**metrics, "dm_qlike_stat": dm["dm_stat"], "dm_qlike_p": dm["p_value_two_sided"]},
            raw_sha256=raw_sha,
            split_dict=split_dict,
        )

    vol_metrics_df = pd.DataFrame(vol_rows).sort_values("qlike_sq_ret", ascending=True).reset_index(drop=True)

    # Save tables & predictions
    ret_metrics_df.to_csv(REPORTS_DIR / "return_model_comparison.csv", index=False)
    vol_metrics_df.to_csv(REPORTS_DIR / "volatility_model_comparison.csv", index=False)
    ret_preds_df.to_csv(REPORTS_DIR / "return_predictions_test.csv", index=False)
    vol_preds_df.to_csv(REPORTS_DIR / "volatility_predictions_test.csv", index=False)

    # Save complete structured summary JSON for dashboard & report
    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": DEFAULT_SEED,
        "source_raw_csv": processed_meta["source_raw_csv"],
        "source_raw_sha256": raw_sha,
        "source_retrieved_at_utc": processed_meta["source_retrieved_at_utc"],
        "feature_count": len(feature_cols),
        "feature_names": feature_cols,
        "split": split_dict,
        "volatility_benchmark": vol_bench_name,
        "econometric_params": {k: v["params"] for k, v in econ_vol_models.items()},
        "arima_params": {k: v["params"] for k, v in econ_ret_models.items()},
        "ml_params": {
            **{k: v["params"] for k, v in ml_ret_models.items()},
            **{k: v["params"] for k, v in ml_vol_models.items()},
        },
        "dl_params": {
            **{k: v["params"] for k, v in dl_ret_models.items()},
            **{k: v["params"] for k, v in dl_vol_models.items()},
        },
        "xgb_vol_feature_importance": ml_vol_models["XGBoost_Vol"].get("feature_importance"),
        "return_metrics": ret_metrics_df.to_dict(orient="records"),
        "volatility_metrics": vol_metrics_df.to_dict(orient="records"),
    }
    (REPORTS_DIR / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Generate comparison figures
    _generate_comparison_figures(
        ret_metrics_df=ret_metrics_df,
        vol_metrics_df=vol_metrics_df,
        vol_preds_df=vol_preds_df,
        ret_preds_df=ret_preds_df,
        feature_importance_xgb_vol=ml_vol_models["XGBoost_Vol"].get("feature_importance"),
        dl_histories=dl_histories,
        figures_dir=figures_dir,
    )

    logger.info("Pipeline complete. Reports saved to %s", REPORTS_DIR)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_full_pipeline()
