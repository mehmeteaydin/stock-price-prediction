"""Full-only offline integration test for 756-day repeated statistical benchmark CLI."""

import csv
import io
import json
import math
import random
import struct
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

from stock_price_prediction.cli.main import run
from stock_price_prediction.data import DEFAULT_MACRO_SYMBOLS
from stock_price_prediction.reporting import DISCLAIMER
from stock_price_prediction.types import (
    MacroSeries,
    MarketDataset,
    OHLCVRecord,
    PriceRecord,
    QuarterlyStatementSnapshot,
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _read_png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == _PNG_SIGNATURE
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


class _ThreeYearOfflineProvider:
    def __init__(self, *, trading_days: int = 756, seed: int = 2026) -> None:
        self._trading_days = trading_days
        self._seed = seed

    def fetch_market_dataset(
        self,
        ticker: str,
        *,
        today_utc: date | None = None,
        min_trading_days: int = 500,
    ) -> MarketDataset:
        _ = min_trading_days
        rng = random.Random(self._seed)
        ref_date = today_utc if today_utc is not None else date(2026, 12, 12)
        trading_dates: list[date] = []
        cursor = date(2024, 1, 2)
        while len(trading_dates) < self._trading_days:
            if cursor.weekday() < 5:
                trading_dates.append(cursor)
            cursor += timedelta(days=1)

        price = 175.0
        ohlcv: list[OHLCVRecord] = []
        for day in trading_dates:
            step = 0.08 + rng.uniform(-2.1, 2.2)
            close = max(50.0, price + step)
            ohlcv.append(
                OHLCVRecord(
                    trading_date=day,
                    open=price,
                    high=max(price, close) + 0.9,
                    low=min(price, close) - 0.9,
                    close=close,
                    volume=1_200_000.0 + rng.uniform(-150_000.0, 200_000.0),
                )
            )
            price = close

        macros: list[MacroSeries] = []
        for idx, sym in enumerate(DEFAULT_MACRO_SYMBOLS):
            m_price = 25.0 + idx * 14.0
            recs: list[PriceRecord] = []
            for day in trading_dates:
                m_price = max(1.0, m_price + 0.03 + rng.uniform(-0.8, 0.85))
                recs.append(PriceRecord(trading_date=day, close=m_price))
            macros.append(MacroSeries(symbol=sym, records=tuple(recs)))

        quarters = tuple(
            QuarterlyStatementSnapshot(
                statement_name="quarterly_income_stmt",
                period_end=date(2024, 3, 31) + timedelta(days=91 * q_idx),
                metrics=(
                    ("Total Revenue", 90_000.0 + q_idx * 3_500.0),
                    ("Net Income", 21_000.0 + q_idx * 850.0),
                ),
            )
            for q_idx in range(8)
        )
        return MarketDataset(
            ticker=ticker,
            ohlcv=tuple(ohlcv),
            quarterly_statements=quarters,
            macro_series=tuple(macros),
            fetched_utc_date=ref_date,
        )


@pytest.mark.slow
def test_end_to_end_statistical_benchmark_cli_and_charts(tmp_path: Path) -> None:
    """AC-7: 756-day offline --benchmark-runs 20 produces deterministic JSON/CSV and both PNGs."""
    provider = _ThreeYearOfflineProvider(trading_days=756, seed=2026)
    cache_dir = tmp_path / "cache"
    json_a = tmp_path / "bench_a.json"
    json_b = tmp_path / "bench_b.json"
    csv_a = tmp_path / "bench_a.csv"
    csv_b = tmp_path / "bench_b.csv"
    charts_a = tmp_path / "charts_a"
    charts_b = tmp_path / "charts_b"

    out_a = io.StringIO()
    err_a = io.StringIO()
    code_a = run(
        [
            "--ticker",
            "AAPL",
            "--cache-dir",
            str(cache_dir),
            "--benchmark-runs",
            "20",
            "--output-json",
            str(json_a),
            "--output-csv",
            str(csv_a),
            "--charts-dir",
            str(charts_a),
        ],
        stdout=out_a,
        stderr=err_a,
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    code_b = run(
        [
            "--ticker",
            "AAPL",
            "--cache-dir",
            str(cache_dir),
            "--benchmark-runs",
            "20",
            "--output-json",
            str(json_b),
            "--output-csv",
            str(csv_b),
            "--charts-dir",
            str(charts_b),
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        provider=provider,
        today_utc=date(2026, 12, 12),
    )

    assert code_a == 0
    assert code_b == 0
    assert err_a.getvalue() == ""
    assert json_a.read_text(encoding="utf-8") == json_b.read_text(encoding="utf-8")
    assert csv_a.read_text(encoding="utf-8") == csv_b.read_text(encoding="utf-8")

    dist_a = charts_a / "aapl_model_distributions.png"
    dist_b = charts_b / "aapl_model_distributions.png"
    mat_a = charts_a / "aapl_hypothesis_matrix.png"
    mat_b = charts_b / "aapl_hypothesis_matrix.png"
    assert dist_a.is_file()
    assert mat_a.is_file()
    assert _read_png_dimensions(dist_a) == (1650, 825)
    assert _read_png_dimensions(mat_a) == (1200, 1020)
    assert dist_a.read_bytes() == dist_b.read_bytes()
    assert mat_a.read_bytes() == mat_b.read_bytes()
    assert "matplotlib.pyplot" not in sys.modules

    payload = json.loads(json_a.read_text(encoding="utf-8"))
    assert payload["mode"] == "walk-forward"
    assert payload["n_runs"] == 20
    assert payload["notice"] == DISCLAIMER
    expected_models = {
        "NaiveBaseline",
        "Ridge",
        "HistGradientBoostingRegressor",
        "RandomForest",
        "MLP",
    }
    assert set(payload["models"].keys()) == expected_models
    for name in expected_models:
        model_data = payload["models"][name]
        assert len(model_data["runs"]) == 20
        assert math.isfinite(model_data["mae"]["mean"])
        assert math.isfinite(model_data["shapiro_mae"]["p_value"])
        assert math.isfinite(model_data["directional_binomial"]["p_value"])

    assert math.isfinite(payload["friedman"]["statistic"])
    assert math.isfinite(payload["friedman"]["p_value"])
    assert len(payload["pairwise_wilcoxon"]) == 10  # C(5, 2)
    assert len(payload["diebold_mariano"]) == 10  # C(5, 2)

    with csv_a.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 100  # 5 models * 20 runs
    assert all(row["notice"] == DISCLAIMER for row in rows)
    assert DISCLAIMER in out_a.getvalue()
