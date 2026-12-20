"""PyTorch deep learning sequence models for return and volatility forecasting.

Implements compact, regularized LSTM, GRU, and Hybrid GARCH-LSTM architectures
with strict chronological windowing, training-only feature scaling, early
stopping on the validation set, and deterministic seeding.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import DEFAULT_SEED, set_global_seed
from src.features.build_features import fit_scale_splits

logger = logging.getLogger(__name__)


def _build_causal_sequences(
    X_all: np.ndarray,
    target_indices: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    """Build sliding sequences ending at index ``t`` for each ``t`` in ``target_indices``.

    Guaranteed strictly causal: slice is ``X_all[t - seq_len + 1 : t + 1]``.
    """
    seqs = [X_all[t - seq_len + 1 : t + 1] for t in target_indices]
    return np.asarray(seqs, dtype=np.float32)


class RecurrentForecaster(nn.Module):
    """Compact regularized LSTM or GRU sequence forecaster."""

    def __init__(
        self,
        input_dim: int,
        cell_type: str = "LSTM",
        hidden_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.25,
        positive_output: bool = False,
        init_log_scale: float = -9.0,
    ) -> None:
        super().__init__()
        self.positive_output = positive_output
        rnn_cls = nn.LSTM if cell_type.upper() == "LSTM" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        if positive_output:
            # Initialize bias near typical daily variance scale (log-space) for stable QLIKE convergence
            nn.init.constant_(self.head[-1].bias, init_log_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        raw = self.head(out[:, -1, :]).squeeze(-1)
        if self.positive_output:
            # Exponential variance head bounded safely to avoid overflow/underflow
            return torch.exp(torch.clamp(raw, min=-18.0, max=-2.0))
        return raw


def _qlike_torch_loss(var_pred: torch.Tensor, var_true: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Strictly consistent Patton (2011) QLIKE loss in PyTorch."""
    v = torch.clamp(var_true, min=eps)
    h = torch.clamp(var_pred, min=eps)
    ratio = v / h
    return torch.mean(ratio - torch.log(ratio) - 1.0)


def _train_recurrent_model(
    X_full: np.ndarray,
    y_full: np.ndarray,
    train_end_idx: int,
    val_end_idx: int,
    cell_type: str,
    task: str,
    seq_len: int = 21,
    hidden_dim: int = 32,
    num_layers: int = 2,
    dropout: float = 0.25,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    batch_size: int = 64,
    max_epochs: int = 60,
    patience: int = 10,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Train one recurrent model with zero leakage and validation early stopping."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fit scaler STRICTLY on training rows [:train_end_idx]
    X_tr_raw = X_full[:train_end_idx]
    X_va_raw = X_full[train_end_idx:val_end_idx]
    X_te_raw = X_full[val_end_idx:]
    X_tr_s, X_va_s, X_te_s, _ = fit_scale_splits(X_tr_raw, X_va_raw, X_te_raw)
    X_all_s = np.vstack([X_tr_s, X_va_s, X_te_s])

    tr_idx = np.arange(seq_len - 1, train_end_idx)
    va_idx = np.arange(train_end_idx, val_end_idx)
    te_idx = np.arange(val_end_idx, len(X_full))

    X_tr_seq = _build_causal_sequences(X_all_s, tr_idx, seq_len)
    X_va_seq = _build_causal_sequences(X_all_s, va_idx, seq_len)
    X_te_seq = _build_causal_sequences(X_all_s, te_idx, seq_len)

    y_tr = y_full[tr_idx].astype(np.float32)
    y_va = y_full[va_idx].astype(np.float32)

    is_vol = task == "volatility"
    init_log_scale = float(np.log(np.maximum(np.mean(y_tr), 1e-6))) if is_vol else 0.0

    # For return forecasting, scale target slightly (x100) for gradient conditioning
    target_scale = 100.0 if not is_vol else 1.0
    y_tr_t = torch.tensor(y_tr * target_scale, dtype=torch.float32)
    y_va_t = torch.tensor(y_va * target_scale, dtype=torch.float32, device=device)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_seq), y_tr_t),
        batch_size=batch_size,
        shuffle=False,  # Keep chronological batch order
    )

    model = RecurrentForecaster(
        input_dim=X_full.shape[1],
        cell_type=cell_type,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        positive_output=is_vol,
        init_log_scale=init_log_scale,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = _qlike_torch_loss if is_vol else nn.HuberLoss(delta=1.0)

    X_va_tensor = torch.tensor(X_va_seq, device=device)
    X_te_tensor = torch.tensor(X_te_seq, device=device)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        batch_losses: list[float] = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            va_preds = model(X_va_tensor)
            val_loss = float(criterion(va_preds, y_va_t).item())

        tr_loss = float(np.mean(batch_losses))
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss})

        if val_loss < best_val_loss - 1e-7:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_val = model(X_va_tensor).cpu().numpy() / target_scale
        pred_test = model(X_te_tensor).cpu().numpy() / target_scale

    return {
        "family": "dl",
        "params": {
            "cell_type": cell_type,
            "seq_len": seq_len,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 6),
            "device": str(device),
            "seed": seed,
        },
        "pred_val": pred_val,
        "pred_test": pred_test,
        "history": history,
        "state_dict": best_state,
    }


def train_dl_return_models(
    X_full: np.ndarray,
    y_full: np.ndarray,
    train_end_idx: int,
    val_end_idx: int,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, Any]]:
    """Train PyTorch LSTM and GRU models for next-day log return prediction."""
    results: dict[str, dict[str, Any]] = {}
    for cell in ("LSTM", "GRU"):
        name = f"{cell}_Return"
        logger.info("Training %s ...", name)
        results[name] = _train_recurrent_model(
            X_full=X_full,
            y_full=y_full,
            train_end_idx=train_end_idx,
            val_end_idx=val_end_idx,
            cell_type=cell,
            task="return",
            seq_len=21,
            hidden_dim=32,
            num_layers=2,
            dropout=0.30,
            lr=1e-3,
            weight_decay=1e-2,
            max_epochs=45,
            patience=8,
            seed=seed,
        )
    return results


def train_dl_volatility_models(
    X_full: np.ndarray,
    var_sq_full: np.ndarray,
    train_end_idx: int,
    val_end_idx: int,
    garch_log_var_feature: np.ndarray | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, Any]]:
    """Train PyTorch LSTM, GRU, and Hybrid GARCH-LSTM models with QLIKE loss."""
    results: dict[str, dict[str, Any]] = {}
    for cell in ("LSTM", "GRU"):
        name = f"{cell}_Vol_QLIKE"
        logger.info("Training %s ...", name)
        results[name] = _train_recurrent_model(
            X_full=X_full,
            y_full=var_sq_full,
            train_end_idx=train_end_idx,
            val_end_idx=val_end_idx,
            cell_type=cell,
            task="volatility",
            seq_len=21,
            hidden_dim=32,
            num_layers=2,
            dropout=0.25,
            lr=1e-3,
            weight_decay=1e-3,
            max_epochs=60,
            patience=10,
            seed=seed,
        )

    if garch_log_var_feature is not None:
        X_hybrid = np.column_stack([X_full, garch_log_var_feature.reshape(-1, 1)])
        name = "Hybrid_GARCH_LSTM_Vol"
        logger.info("Training %s ...", name)
        results[name] = _train_recurrent_model(
            X_full=X_hybrid,
            y_full=var_sq_full,
            train_end_idx=train_end_idx,
            val_end_idx=val_end_idx,
            cell_type="LSTM",
            task="volatility",
            seq_len=21,
            hidden_dim=32,
            num_layers=2,
            dropout=0.25,
            lr=1e-3,
            weight_decay=1e-3,
            max_epochs=60,
            patience=10,
            seed=seed,
        )
    return results
