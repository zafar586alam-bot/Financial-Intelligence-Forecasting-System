"""Machine learning models for NIFTY 50 return and volatility forecasting.

Models: Ridge, ElasticNet, RandomForestRegressor, XGBRegressor.
All feature scaling and hyperparameter selection are performed strictly on
training/validation splits with zero access to the locked test set.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from xgboost import XGBRegressor

from src.config import DEFAULT_SEED
from src.evaluation.metrics import qlike_loss, rmse
from src.features.build_features import fit_scale_splits

logger = logging.getLogger(__name__)


def _duan_smearing_factor(log_residuals: np.ndarray, max_clip: float = 5.0) -> float:
    """Compute Duan (1983) smearing retransformation factor on training residuals."""
    clipped = np.clip(log_residuals, -10.0, 10.0)
    factor = float(np.mean(np.exp(clipped)))
    return float(np.clip(factor, 0.25, max_clip))


def train_ml_return_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, Any]]:
    """Train and tune ML regressors for next-day log return prediction."""
    X_tr_s, X_va_s, X_te_s, _ = fit_scale_splits(X_train, X_val, X_test)
    results: dict[str, dict[str, Any]] = {}

    # 1. Ridge (alpha selected on validation RMSE)
    best_ridge = None
    best_val = float("inf")
    best_alpha = 100.0
    for alpha in (1.0, 10.0, 100.0, 1000.0, 5000.0):
        m = Ridge(alpha=alpha)
        m.fit(X_tr_s, y_train)
        score = rmse(y_val, m.predict(X_va_s))
        if score < best_val:
            best_val = score
            best_alpha = alpha
            best_ridge = m
    assert best_ridge is not None
    results["Ridge"] = {
        "family": "ml",
        "params": {"alpha": best_alpha},
        "pred_val": best_ridge.predict(X_va_s),
        "pred_test": best_ridge.predict(X_te_s),
        "model": best_ridge,
    }

    # 2. ElasticNet (strong regularization suitable for low-SNR daily returns)
    best_en = None
    best_val = float("inf")
    best_en_params: dict[str, float] = {}
    for alpha in (1e-4, 5e-4, 1e-3, 5e-3):
        for l1_ratio in (0.2, 0.5, 0.8):
            m = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000, random_state=seed)
            m.fit(X_tr_s, y_train)
            score = rmse(y_val, m.predict(X_va_s))
            if score < best_val:
                best_val = score
                best_en_params = {"alpha": alpha, "l1_ratio": l1_ratio}
                best_en = m
    assert best_en is not None
    results["ElasticNet"] = {
        "family": "ml",
        "params": best_en_params,
        "pred_val": best_en.predict(X_va_s),
        "pred_test": best_en.predict(X_te_s),
        "model": best_en,
    }

    # 3. Random Forest (constrained depth to limit overfitting on noisy returns)
    best_rf = None
    best_val = float("inf")
    best_rf_params: dict[str, Any] = {}
    for max_depth in (3, 5, 8):
        m = RandomForestRegressor(
            n_estimators=300,
            max_depth=max_depth,
            min_samples_leaf=25,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        )
        m.fit(X_train, y_train)
        score = rmse(y_val, m.predict(X_val))
        if score < best_val:
            best_val = score
            best_rf_params = {"n_estimators": 300, "max_depth": max_depth, "min_samples_leaf": 25}
            best_rf = m
    assert best_rf is not None
    results["RandomForest"] = {
        "family": "ml",
        "params": best_rf_params,
        "pred_val": best_rf.predict(X_val),
        "pred_test": best_rf.predict(X_test),
        "feature_importance": dict(zip(feature_names, [float(v) for v in best_rf.feature_importances_])),
        "model": best_rf,
    }

    # 4. XGBoost (early stopping on validation RMSE only)
    xgb = XGBRegressor(
        n_estimators=600,
        learning_rate=0.02,
        max_depth=3,
        min_child_weight=20,
        subsample=0.75,
        colsample_bytree=0.75,
        reg_alpha=0.1,
        reg_lambda=5.0,
        objective="reg:squarederror",
        early_stopping_rounds=40,
        random_state=seed,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    results["XGBoost"] = {
        "family": "ml",
        "params": {
            "best_iteration": int(xgb.best_iteration),
            "learning_rate": 0.02,
            "max_depth": 3,
            "subsample": 0.75,
            "colsample_bytree": 0.75,
            "reg_lambda": 5.0,
        },
        "pred_val": xgb.predict(X_val),
        "pred_test": xgb.predict(X_test),
        "feature_importance": dict(zip(feature_names, [float(v) for v in xgb.feature_importances_])),
        "model": xgb,
    }

    return results


def train_ml_volatility_models(
    X_train: np.ndarray,
    var_sq_train: np.ndarray,
    var_pk_train: np.ndarray,
    X_val: np.ndarray,
    var_sq_val: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    seed: int = DEFAULT_SEED,
    eps: float = 1e-8,
) -> dict[str, dict[str, Any]]:
    """Train ML models for next-day conditional variance forecasting.

    Targets ``log(parkinson_var + eps)`` (much lower noise than ``r_t^2``) and
    retransforms back to variance space using a multiplicative calibration factor
    fit strictly on ``train`` (Duan smearing scaled to match mean ``r_t^2`` on train
    so predictions remain unbiased in squared-return variance units for QLIKE!).
    """
    X_tr_s, X_va_s, X_te_s, _ = fit_scale_splits(X_train, X_val, X_test)
    y_log_tr = np.log(np.maximum(var_pk_train, 0.0) + eps)
    y_log_va_proxy = np.log(np.maximum(var_sq_val, 0.0) + eps)

    def _calibrate_scale(raw_var_tr: np.ndarray) -> float:
        # Multiplicative scale so mean predicted variance equals mean realized r_t^2 on train
        mean_pred = float(np.mean(np.maximum(raw_var_tr, eps)))
        mean_true = float(np.mean(np.maximum(var_sq_train, 0.0)))
        if mean_pred <= 0.0:
            return 1.0
        return float(np.clip(mean_true / mean_pred, 0.2, 10.0))

    results: dict[str, dict[str, Any]] = {}

    # 1. Ridge on log variance
    best_ridge = None
    best_q = float("inf")
    best_alpha = 100.0
    best_scale = 1.0
    for alpha in (1.0, 10.0, 100.0, 500.0, 2000.0):
        m = Ridge(alpha=alpha)
        m.fit(X_tr_s, y_log_tr)
        tr_pred_log = m.predict(X_tr_s)
        smear = _duan_smearing_factor(y_log_tr - tr_pred_log)
        scale = _calibrate_scale(np.exp(tr_pred_log) * smear)
        va_pred_var = np.maximum(np.exp(m.predict(X_va_s)) * smear * scale, 1e-10)
        q = qlike_loss(var_sq_val, va_pred_var)
        if q < best_q:
            best_q = q
            best_alpha = alpha
            best_ridge = m
            best_scale = smear * scale
    assert best_ridge is not None
    results["Ridge_Vol"] = {
        "family": "ml",
        "params": {"alpha": best_alpha, "retransform_factor": round(best_scale, 4)},
        "pred_val": np.maximum(np.exp(best_ridge.predict(X_va_s)) * best_scale, 1e-10),
        "pred_test": np.maximum(np.exp(best_ridge.predict(X_te_s)) * best_scale, 1e-10),
        "model": best_ridge,
    }

    # 2. Random Forest on log variance
    best_rf = None
    best_q = float("inf")
    best_rf_depth = 5
    best_rf_scale = 1.0
    for max_depth in (4, 6, 9):
        m = RandomForestRegressor(
            n_estimators=300,
            max_depth=max_depth,
            min_samples_leaf=20,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        )
        m.fit(X_train, y_log_tr)
        tr_pred_log = m.predict(X_train)
        smear = _duan_smearing_factor(y_log_tr - tr_pred_log)
        scale = _calibrate_scale(np.exp(tr_pred_log) * smear)
        va_pred_var = np.maximum(np.exp(m.predict(X_val)) * smear * scale, 1e-10)
        q = qlike_loss(var_sq_val, va_pred_var)
        if q < best_q:
            best_q = q
            best_rf_depth = max_depth
            best_rf = m
            best_rf_scale = smear * scale
    assert best_rf is not None
    results["RandomForest_Vol"] = {
        "family": "ml",
        "params": {"n_estimators": 300, "max_depth": best_rf_depth, "retransform_factor": round(best_rf_scale, 4)},
        "pred_val": np.maximum(np.exp(best_rf.predict(X_val)) * best_rf_scale, 1e-10),
        "pred_test": np.maximum(np.exp(best_rf.predict(X_test)) * best_rf_scale, 1e-10),
        "feature_importance": dict(zip(feature_names, [float(v) for v in best_rf.feature_importances_])),
        "model": best_rf,
    }

    # 3. XGBoost on log variance (early stopping on validation log-MSE against squared return proxy)
    xgb = XGBRegressor(
        n_estimators=600,
        learning_rate=0.02,
        max_depth=3,
        min_child_weight=20,
        subsample=0.75,
        colsample_bytree=0.75,
        reg_alpha=0.1,
        reg_lambda=5.0,
        objective="reg:squarederror",
        early_stopping_rounds=40,
        random_state=seed,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_log_tr, eval_set=[(X_val, y_log_va_proxy)], verbose=False)
    tr_pred_log = xgb.predict(X_train)
    smear = _duan_smearing_factor(y_log_tr - tr_pred_log)
    scale = _calibrate_scale(np.exp(tr_pred_log) * smear)
    xgb_factor = smear * scale
    results["XGBoost_Vol"] = {
        "family": "ml",
        "params": {
            "best_iteration": int(xgb.best_iteration),
            "learning_rate": 0.02,
            "max_depth": 3,
            "retransform_factor": round(xgb_factor, 4),
        },
        "pred_val": np.maximum(np.exp(xgb.predict(X_val)) * xgb_factor, 1e-10),
        "pred_test": np.maximum(np.exp(xgb.predict(X_test)) * xgb_factor, 1e-10),
        "feature_importance": dict(zip(feature_names, [float(v) for v in xgb.feature_importances_])),
        "model": xgb,
    }

    return results
