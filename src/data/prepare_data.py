"""Prepare verified, leak-free processed market data from immutable raw snapshots.

Reads the latest (or specified) raw CSV + metadata JSON from ``data/raw/``,
verifies the SHA-256 checksum, enforces strict chronological ordering, handles
duplicate/missing OHLC rows transparently, computes backward-looking returns
and range-based variance proxies, and saves the processed dataset + provenance
sidecar into ``data/processed/``.

Never modifies any file inside ``data/raw/``.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR
from src.data.download_data import compute_sha256

logger = logging.getLogger(__name__)


def find_latest_raw_snapshot(raw_dir: Path = DATA_RAW_DIR) -> tuple[Path, Path]:
    """Locate the most recent raw NIFTY 50 CSV and matching metadata JSON."""
    meta_files = sorted(raw_dir.glob("nifty50_*_raw_*.metadata.json"))
    if not meta_files:
        raise FileNotFoundError(
            f"No raw snapshot metadata files found in {raw_dir}. "
            "Run: python -m src.data.download_data first."
        )
    meta_path = meta_files[-1]
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    csv_path = raw_dir / metadata["raw_csv_filename"]
    if not csv_path.exists():
        raise FileNotFoundError(f"Referenced raw CSV not found: {csv_path}")
    return csv_path, meta_path


def verify_raw_integrity(csv_path: Path, meta_path: Path) -> dict[str, Any]:
    """Verify the raw CSV SHA-256 digest against its recorded metadata sidecar."""
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_sha = compute_sha256(csv_path)
    expected_sha = metadata["raw_csv_sha256"]
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {csv_path.name}: expected {expected_sha}, got {actual_sha}"
        )
    return metadata


def compute_returns_and_range_proxies(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw OHLC data transparently and derive backward-looking base series.

    Note: Does NOT drop or impute silently — every cleaning action is counted
    and returned in the summary dictionary.
    """
    cleaning: dict[str, Any] = {}
    out = df.copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    invalid_dates = int(out.index.isna().sum())
    if invalid_dates > 0:
        out = out.loc[out.index.notna()]
    cleaning["dropped_invalid_date_rows"] = invalid_dates

    # Normalize timezone to timezone-naive calendar date (NSE daily session date)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("Asia/Kolkata").tz_localize(None)
    out.index = out.index.normalize()
    out.index.name = "Date"

    # Sort chronologically before deduplicating
    was_monotonic = bool(out.index.is_monotonic_increasing)
    out = out.sort_index()
    cleaning["was_monotonic_before_sort"] = was_monotonic

    dup_count = int(out.index.duplicated(keep="last").sum())
    if dup_count > 0:
        out = out.loc[~out.index.duplicated(keep="last")]
    cleaning["dropped_duplicate_date_rows"] = dup_count

    numeric_cols = [c for c in ("Open", "High", "Low", "Close", "Adj Close", "Volume") if c in out.columns]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    rows_before_ohlc_drop = len(out)
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out.loc[(out["Open"] > 0) & (out["High"] > 0) & (out["Low"] > 0) & (out["Close"] > 0)]
    cleaning["dropped_missing_or_nonpositive_ohlc_rows"] = int(rows_before_ohlc_drop - len(out))

    # Flag any OHLC ordering anomalies without silently altering prices
    ohlc_invalid_mask = (
        (out["High"] < out["Low"])
        | (out["High"] < out[["Open", "Close"]].max(axis=1))
        | (out["Low"] > out[["Open", "Close"]].min(axis=1))
    )
    cleaning["ohlc_ordering_anomaly_rows"] = int(ohlc_invalid_mask.sum())
    out["ohlc_anomaly_flag"] = ohlc_invalid_mask.astype(int)

    # Flag unreliable Volume (common for ^NSEI on Yahoo Finance)
    if "Volume" in out.columns:
        zero_vol_pct = float((out["Volume"] == 0).mean() * 100.0) if len(out) > 0 else 0.0
        cleaning["zero_volume_pct"] = round(zero_vol_pct, 4)
        cleaning["volume_reliable_for_modeling"] = bool(zero_vol_pct < 5.0 and out["Volume"].isna().mean() < 0.05)

    # Backward-looking returns (row t uses close_t and close_{t-1})
    out["simple_ret"] = out["Close"].pct_change(fill_method=None)
    out["log_ret"] = np.log(out["Close"] / out["Close"].shift(1))
    out["pct_log_ret"] = out["log_ret"] * 100.0  # Percent units improve GARCH MLE conditioning

    # Backward-looking daily variance proxies
    out["sq_log_ret"] = out["log_ret"] ** 2
    hl_ratio = np.where(out["High"] >= out["Low"], out["High"] / out["Low"], np.nan)
    oc_ratio = out["Close"] / out["Open"]
    ln_hl = np.log(hl_ratio)
    ln_co = np.log(oc_ratio)

    out["parkinson_var"] = (ln_hl**2) / (4.0 * np.log(2.0))
    gk_raw = 0.5 * (ln_hl**2) - (2.0 * np.log(2.0) - 1.0) * (ln_co**2)
    # Clip rare numerical negatives on extreme opening jumps strictly to 0.0 for variance proxy consistency
    out["garman_klass_var"] = np.maximum(gk_raw, 0.0)
    out["garman_klass_var"] = out["garman_klass_var"].where(~np.isnan(gk_raw), np.nan)

    # Drop the single first row that lacks t-1 return
    first_ret_na = int(out["log_ret"].isna().sum())
    out = out.dropna(subset=["log_ret"])
    cleaning["dropped_initial_missing_return_rows"] = first_ret_na
    cleaning["final_row_count"] = int(len(out))
    cleaning["date_min"] = out.index.min().strftime("%Y-%m-%d") if len(out) else None
    cleaning["date_max"] = out.index.max().strftime("%Y-%m-%d") if len(out) else None
    cleaning["check_adj_close_equals_close"] = bool(
        "Adj Close" in out.columns and np.allclose(out["Close"].values, out["Adj Close"].values, rtol=1e-9, atol=1e-6, equal_nan=True)
    )
    return out, cleaning


def prepare_dataset(
    raw_csv: Path | None = None,
    raw_meta: Path | None = None,
    output_dir: Path = DATA_PROCESSED_DIR,
) -> tuple[Path, Path, dict[str, Any]]:
    """Run full verified raw-to-processed pipeline and write CSV + metadata."""
    if raw_csv is None or raw_meta is None:
        raw_csv, raw_meta = find_latest_raw_snapshot()

    raw_metadata = verify_raw_integrity(raw_csv, raw_meta)
    raw_df = pd.read_csv(raw_csv, index_col=0)
    processed_df, cleaning = compute_returns_and_range_proxies(raw_df)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_csv = output_dir / "nifty50_processed.csv"
    out_meta = output_dir / "nifty50_processed.metadata.json"

    processed_df.to_csv(out_csv, index=True, index_label="Date")
    processed_meta: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_raw_csv": raw_csv.name,
        "source_raw_sha256": raw_metadata["raw_csv_sha256"],
        "source_retrieved_at_utc": raw_metadata["retrieved_at_utc"],
        "processed_csv_sha256": compute_sha256(out_csv),
        "cleaning_summary": cleaning,
        "columns": list(processed_df.columns),
    }
    out_meta.write_text(json.dumps(processed_meta, indent=2), encoding="utf-8")

    logger.info(
        "Saved processed dataset: %s (%d rows, %s to %s)",
        out_csv,
        cleaning["final_row_count"],
        cleaning["date_min"],
        cleaning["date_max"],
    )
    return out_csv, out_meta, processed_meta


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Build verified processed NIFTY 50 dataset from raw snapshot.")
    parser.add_argument("--raw-csv", type=Path, default=None, help="Optional path to specific raw CSV.")
    parser.add_argument("--raw-meta", type=Path, default=None, help="Optional path to matching raw metadata JSON.")
    parser.add_argument("--output-dir", type=Path, default=DATA_PROCESSED_DIR)
    args = parser.parse_args()

    _, _, meta = prepare_dataset(raw_csv=args.raw_csv, raw_meta=args.raw_meta, output_dir=args.output_dir)
    print(json.dumps(meta["cleaning_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
