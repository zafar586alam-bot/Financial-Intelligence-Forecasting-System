"""Central project configuration and reproducibility utilities.

This module defines canonical repository paths, default dataset parameters,
and deterministic seeding helpers shared across future data, econometrics,
machine learning, deep learning, and evaluation modules.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

# Canonical repository layout
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
MLFLOW_TRACKING_DIR: Path = EXPERIMENTS_DIR / "mlruns"
MLFLOW_DB_PATH: Path = EXPERIMENTS_DIR / "mlflow.db"
MLFLOW_ARTIFACTS_DIR: Path = EXPERIMENTS_DIR / "mlartifacts"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

# Default market data source parameters
DEFAULT_TICKER: str = "^NSEI"
DEFAULT_INTERVAL: str = "1d"
DEFAULT_START_DATE: str = "2007-09-17"  # Earliest commonly reported ^NSEI date on Yahoo Finance
EXPECTED_OHLCV_COLUMNS: tuple[str, ...] = (
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
)

# Default global random seed for reproducible experiments
DEFAULT_SEED: int = 42


def get_mlflow_tracking_uri(db_path: Path | None = None) -> str:
    """Return a local SQLite MLflow tracking URI under ``experiments/``."""
    target = (db_path or MLFLOW_DB_PATH).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{target.as_posix()}"


def set_global_seed(seed: int = DEFAULT_SEED, deterministic_torch: bool = True) -> None:
    """Set random seeds across available standard, scientific, and DL libraries.

    Parameters
    ----------
    seed:
        Non-negative integer seed value to apply across libraries.
    deterministic_torch:
        If True and PyTorch is installed, enable deterministic algorithm flags
        where supported (may slightly reduce GPU throughput).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
