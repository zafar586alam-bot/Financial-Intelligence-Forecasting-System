"""Modular NIFTY 50 (^NSEI) raw market data retrieval and quality audit script.

This module is strictly isolated from model training, feature engineering, and
imputation. It downloads raw daily OHLCV observations from Yahoo Finance via
``yfinance``, preserves raw snapshots immutably with SHA-256 checksums and
retrieval metadata, and computes a read-only data quality report without
modifying or fabricating any observations.

Example CLI usage:
    python -m src.data.download_data --ticker "^NSEI" --start 2007-09-17 --print-report
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import platform
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATA_RAW_DIR, DEFAULT_INTERVAL, DEFAULT_START_DATE, DEFAULT_TICKER

logger = logging.getLogger(__name__)

CANONICAL_COLUMNS: tuple[str, ...] = (
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
)
EXTREME_MOVE_THRESHOLD: float = 0.10  # Informational audit flag only (10% daily move)


def sanitize_ticker_for_filename(ticker: str) -> str:
    """Convert a market ticker such as ``^NSEI`` into a filesystem-safe token."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "", ticker).upper()
    return cleaned or "UNKNOWN"


def normalize_ohlcv_columns(df: pd.DataFrame, ticker: str | None = None) -> pd.DataFrame:
    """Flatten MultiIndex columns returned by newer ``yfinance`` versions.

    Does not alter observation values, rows, or timestamps.
    """
    normalized = df.copy()
    if isinstance(normalized.columns, pd.MultiIndex):
        if ticker is not None and ticker in normalized.columns.get_level_values(-1):
            normalized = normalized.xs(ticker, axis=1, level=-1)
        else:
            normalized.columns = normalized.columns.get_level_values(0)

    normalized.columns = [str(col).strip() for col in normalized.columns]
    if normalized.index.name is None:
        normalized.index.name = "Date"
    return normalized


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a saved file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_yfinance_data(
    ticker: str = DEFAULT_TICKER,
    start: str | None = DEFAULT_START_DATE,
    end: str | None = None,
    interval: str = DEFAULT_INTERVAL,
    auto_adjust: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Download raw historical market data using ``yfinance``.

    Returns
    -------
    tuple[pd.DataFrame, str]
        The normalized (unimputed, unaltered) DataFrame and the installed
        ``yfinance`` version string.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "yfinance is required to download market data. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    yf_version = getattr(yf, "__version__", "unknown")
    download_kwargs: dict[str, Any] = {
        "tickers": ticker,
        "start": start,
        "end": end,
        "interval": interval,
        "auto_adjust": auto_adjust,
        "progress": False,
        "actions": False,
    }

    sig = inspect.signature(yf.download)
    if "multi_level_index" in sig.parameters:
        download_kwargs["multi_level_index"] = False

    logger.info(
        "Requesting %s (interval=%s, start=%s, end=%s, auto_adjust=%s) via yfinance %s",
        ticker,
        interval,
        start,
        end,
        auto_adjust,
        yf_version,
    )
    raw_df = yf.download(**download_kwargs)

    if raw_df is None or raw_df.empty:
        raise ValueError(
            f"No data returned by yfinance for ticker={ticker!r}, "
            f"start={start!r}, end={end!r}, interval={interval!r}."
        )

    normalized_df = normalize_ohlcv_columns(raw_df, ticker=ticker)
    return normalized_df, yf_version


def inspect_market_data(
    df: pd.DataFrame,
    extreme_move_threshold: float = EXTREME_MOVE_THRESHOLD,
) -> dict[str, Any]:
    """Run read-only quality diagnostics on a raw OHLCV DataFrame.

    This function never mutates, imputes, drops, or fabricates rows.
    """
    row_count = int(len(df))
    columns = [str(col) for col in df.columns]
    missing_canonical_cols = [col for col in CANONICAL_COLUMNS if col not in columns]

    index_dt = pd.to_datetime(df.index, errors="coerce")
    invalid_date_count = int(index_dt.isna().sum())
    valid_dates = index_dt.dropna()

    duplicate_date_count = int(index_dt.duplicated().sum())
    is_monotonic_increasing = bool(index_dt.is_monotonic_increasing)

    date_min: str | None = None
    date_max: str | None = None
    business_days_in_span: int | None = None
    missing_weekdays_approx: int | None = None

    if len(valid_dates) > 0:
        min_dt = valid_dates.min()
        max_dt = valid_dates.max()
        date_min = min_dt.strftime("%Y-%m-%d")
        date_max = max_dt.strftime("%Y-%m-%d")
        bday_index = pd.bdate_range(start=min_dt.normalize(), end=max_dt.normalize())
        business_days_in_span = int(len(bday_index))
        observed_unique_days = int(valid_dates.normalize().nunique())
        # Approximate only: Mon-Fri span includes NSE market holidays.
        missing_weekdays_approx = max(business_days_in_span - observed_unique_days, 0)

    missing_per_column = {str(col): int(df[col].isna().sum()) for col in df.columns}
    missing_pct_per_column = {
        str(col): round((float(df[col].isna().sum()) / row_count) * 100.0, 4)
        if row_count > 0
        else 0.0
        for col in df.columns
    }
    rows_with_any_nan = int(df.isna().any(axis=1).sum())

    ohlc_checks: dict[str, int] = {}
    if all(col in df.columns for col in ("Open", "High", "Low", "Close")):
        ohlc = df[["Open", "High", "Low", "Close"]].apply(pd.to_numeric, errors="coerce")
        valid_hl = ohlc[["High", "Low"]].dropna()
        valid_ohlc = ohlc.dropna()
        ohlc_checks["high_lt_low"] = int((valid_hl["High"] < valid_hl["Low"]).sum())
        ohlc_checks["high_lt_max_open_close"] = int(
            (valid_ohlc["High"] < valid_ohlc[["Open", "Close"]].max(axis=1)).sum()
        )
        ohlc_checks["low_gt_min_open_close"] = int(
            (valid_ohlc["Low"] > valid_ohlc[["Open", "Close"]].min(axis=1)).sum()
        )
        ohlc_checks["non_positive_price_rows"] = int((ohlc <= 0).any(axis=1).sum())
        ohlc_checks["flat_ohlc_rows"] = int(
            (
                (valid_ohlc["Open"] == valid_ohlc["High"])
                & (valid_ohlc["High"] == valid_ohlc["Low"])
                & (valid_ohlc["Low"] == valid_ohlc["Close"])
            ).sum()
        )

    volume_checks: dict[str, Any] = {}
    if "Volume" in df.columns:
        vol = pd.to_numeric(df["Volume"], errors="coerce")
        volume_checks["zero_volume_count"] = int((vol == 0).sum())
        volume_checks["zero_volume_pct"] = (
            round((float((vol == 0).sum()) / row_count) * 100.0, 4) if row_count > 0 else 0.0
        )
        volume_checks["negative_volume_count"] = int((vol < 0).sum())
        volume_checks["missing_volume_count"] = int(vol.isna().sum())

    extreme_moves: list[dict[str, Any]] = []
    if "Close" in df.columns and is_monotonic_increasing:
        close = pd.to_numeric(df["Close"], errors="coerce")
        simple_ret = close.pct_change(fill_method=None)
        flagged = simple_ret[simple_ret.abs() > extreme_move_threshold]
        for idx, value in flagged.items():
            date_str = pd.Timestamp(idx).strftime("%Y-%m-%d") if pd.notna(idx) else str(idx)
            extreme_moves.append({"date": date_str, "simple_return": round(float(value), 6)})

    return {
        "row_count": row_count,
        "columns": columns,
        "missing_canonical_columns": missing_canonical_cols,
        "date_min": date_min,
        "date_max": date_max,
        "invalid_date_count": invalid_date_count,
        "duplicate_date_count": duplicate_date_count,
        "is_monotonic_increasing": is_monotonic_increasing,
        "business_days_in_span_approx": business_days_in_span,
        "non_trading_weekdays_approx": missing_weekdays_approx,
        "non_trading_weekdays_note": (
            "Includes official NSE holidays as well as any upstream Yahoo Finance gaps. "
            "Cross-check against official NSE holiday calendars before treating gaps as errors."
        ),
        "missing_per_column": missing_per_column,
        "missing_pct_per_column": missing_pct_per_column,
        "rows_with_any_nan": rows_with_any_nan,
        "ohlc_checks": ohlc_checks,
        "volume_checks": volume_checks,
        "extreme_move_threshold": extreme_move_threshold,
        "extreme_move_count": len(extreme_moves),
        "extreme_moves": extreme_moves,
    }


def save_raw_snapshot(
    df: pd.DataFrame,
    output_dir: Path,
    ticker: str,
    interval: str,
    requested_start: str | None,
    requested_end: str | None,
    auto_adjust: bool,
    yfinance_version: str,
    retrieved_at_utc: datetime | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path, dict[str, Any]]:
    """Save an immutable raw CSV snapshot and JSON metadata sidecar.

    Raises
    ------
    FileExistsError
        If the target snapshot already exists and ``overwrite`` is False.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = (retrieved_at_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    stamp = timestamp.strftime("%Y%m%dT%H%M%SZ")
    ticker_token = sanitize_ticker_for_filename(ticker)

    base_name = f"nifty50_{ticker_token}_{interval}_raw_{stamp}"
    csv_path = output_dir / f"{base_name}.csv"
    metadata_path = output_dir / f"{base_name}.metadata.json"

    if not overwrite and (csv_path.exists() or metadata_path.exists()):
        raise FileExistsError(
            f"Raw snapshot already exists ({csv_path.name}). "
            "Raw data preservation prohibits silent overwrites; pass --overwrite only if intentional."
        )

    df.to_csv(csv_path, index=True, index_label=df.index.name or "Date")
    sha256_hash = compute_sha256(csv_path)
    quality_report = inspect_market_data(df)

    metadata: dict[str, Any] = {
        "source": "Yahoo Finance (via yfinance)",
        "ticker": ticker,
        "interval": interval,
        "requested_start": requested_start,
        "requested_end": requested_end,
        "auto_adjust": auto_adjust,
        "retrieved_at_utc": timestamp.isoformat(),
        "raw_csv_filename": csv_path.name,
        "raw_csv_sha256": sha256_hash,
        "environment": {
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "yfinance_version": yfinance_version,
        },
        "quality_report": quality_report,
    }

    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    logger.info("Saved raw snapshot: %s (sha256=%s)", csv_path, sha256_hash[:12])
    logger.info("Saved metadata sidecar: %s", metadata_path)
    return csv_path, metadata_path, metadata


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Download raw NIFTY 50 daily OHLCV data from Yahoo Finance via yfinance "
            "and write an immutable CSV snapshot plus a metadata/quality JSON sidecar."
        )
    )
    parser.add_argument("--ticker", default=DEFAULT_TICKER, help="Yahoo Finance ticker symbol.")
    parser.add_argument(
        "--start",
        default=DEFAULT_START_DATE,
        help="Inclusive start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="Exclusive end date (YYYY-MM-DD). Defaults to latest available session.",
    )
    parser.add_argument(
        "--interval",
        default=DEFAULT_INTERVAL,
        help="Sampling interval (default: 1d).",
    )
    parser.add_argument(
        "--auto-adjust",
        action="store_true",
        help="Request Yahoo Finance auto-adjusted OHLC instead of raw OHLC + Adj Close.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_RAW_DIR,
        help="Directory for immutable raw CSV and metadata snapshots.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing snapshot with the exact same timestamp.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and run data quality inspection without writing files.",
    )
    parser.add_argument(
        "--print-report",
        action="store_true",
        help="Print the JSON quality report to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for raw NIFTY 50 data retrieval."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    df, yf_version = fetch_yfinance_data(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        interval=args.interval,
        auto_adjust=args.auto_adjust,
    )

    if args.dry_run:
        report = inspect_market_data(df)
        logger.info("Dry run complete (%d rows, %s to %s).", report["row_count"], report["date_min"], report["date_max"])
        if args.print_report:
            print(json.dumps(report, indent=2))
        return 0

    _, _, metadata = save_raw_snapshot(
        df=df,
        output_dir=args.output_dir,
        ticker=args.ticker,
        interval=args.interval,
        requested_start=args.start,
        requested_end=args.end,
        auto_adjust=args.auto_adjust,
        yfinance_version=yf_version,
        overwrite=args.overwrite,
    )

    if args.print_report:
        print(json.dumps(metadata["quality_report"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
