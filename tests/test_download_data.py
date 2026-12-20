"""Unit tests for raw market data normalization, validation, and snapshot saving.

All tests operate strictly on small, synthetic in-memory fixtures and temporary
directories. They perform no network calls and never write to ``data/raw/``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.data.download_data import (
    compute_sha256,
    inspect_market_data,
    normalize_ohlcv_columns,
    save_raw_snapshot,
)


def _make_sample_fixture() -> pd.DataFrame:
    """Build a minimal synthetic OHLCV fixture strictly for unit testing."""
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
    return pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0],
            "High": [102.0, 103.0, 104.0, 105.0],
            "Low": [99.0, 100.0, 101.0, 102.0],
            "Close": [101.0, 102.0, 103.0, 104.0],
            "Adj Close": [101.0, 102.0, 103.0, 104.0],
            "Volume": [0, 0, 1000, 0],
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )


def test_normalize_ohlcv_columns_flattens_multiindex() -> None:
    df = _make_sample_fixture()
    df.columns = pd.MultiIndex.from_product([df.columns, ["^NSEI"]])
    normalized = normalize_ohlcv_columns(df, ticker="^NSEI")
    assert not isinstance(normalized.columns, pd.MultiIndex)
    assert list(normalized.columns) == ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    assert normalized.index.name == "Date"


def test_inspect_market_data_detects_quality_issues() -> None:
    df = _make_sample_fixture()
    # Introduce a duplicate date, a missing value, an OHLC inversion, and an extreme move
    dup_row = df.iloc[[1]].copy()
    dup_row.loc[:, "High"] = 90.0  # Invalid: High < Low
    dup_row.loc[:, "Open"] = float("nan")
    dirty = pd.concat([df, dup_row])

    report = inspect_market_data(dirty)
    assert report["row_count"] == 5
    assert report["duplicate_date_count"] == 1
    assert report["is_monotonic_increasing"] is False
    assert report["missing_per_column"]["Open"] == 1
    assert report["rows_with_any_nan"] == 1
    assert report["ohlc_checks"]["high_lt_low"] == 1
    assert report["volume_checks"]["zero_volume_count"] == 4


def test_save_raw_snapshot_creates_checksum_and_refuses_overwrite(tmp_path: Path) -> None:
    df = _make_sample_fixture()
    fixed_ts = datetime(2026, 1, 15, 12, 30, 0, tzinfo=timezone.utc)

    csv_path, meta_path, metadata = save_raw_snapshot(
        df=df,
        output_dir=tmp_path,
        ticker="^NSEI",
        interval="1d",
        requested_start="2024-01-01",
        requested_end="2024-01-05",
        auto_adjust=False,
        yfinance_version="test-0.0.0",
        retrieved_at_utc=fixed_ts,
        overwrite=False,
    )

    assert csv_path.exists()
    assert meta_path.exists()
    assert metadata["raw_csv_sha256"] == compute_sha256(csv_path)

    loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert loaded_meta["retrieved_at_utc"] == fixed_ts.isoformat()
    assert loaded_meta["quality_report"]["row_count"] == 4

    with pytest.raises(FileExistsError):
        save_raw_snapshot(
            df=df,
            output_dir=tmp_path,
            ticker="^NSEI",
            interval="1d",
            requested_start="2024-01-01",
            requested_end="2024-01-05",
            auto_adjust=False,
            yfinance_version="test-0.0.0",
            retrieved_at_utc=fixed_ts,
            overwrite=False,
        )
