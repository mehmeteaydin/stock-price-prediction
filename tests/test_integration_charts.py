"""Full-only offline integration test for 3-year multi-model CLI + chart generation."""

import io
import json
import math
import random
import struct
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from stock_price_prediction.cli.main import run
from stock_price_prediction.data import DEFAULT_MACRO_SYMBOLS, YFinanceProvider
from stock_price_prediction.reporting import DISCLAIMER

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class _FakeThreeYearChartTicker:
    def __init__(self, statements: dict[str, pd.DataFrame]) -> None:
        self.quarterly_income_stmt = statements["quarterly_income_stmt"]
        self.quarterly_balance_sheet = statements["quarterly_balance_sheet"]
        self.quarterly_cashflow = statements["quarterly_cashflow"]

    @property
    def info(self) -> dict[str, Any]:
        raise AssertionError("ticker.info must never be read")


class _FakeThreeYearChartYF:
    def __init__(self, trading_days: int = 756, seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self._frames: dict[str, pd.DataFrame] = {
            "AAPL": self._build_frame("AAPL", trading_days, start_price=160.0),
        }
        for idx, sym in enumerate(DEFAULT_MACRO_SYMBOLS):
            self._frames[sym] = self._build_frame(
                sym,
                trading_days,
                start_price=20.0 + idx * 12.0,
            )
        quarter_dates = [
            pd.Timestamp("2024-03-31", tz="UTC"),
            pd.Timestamp("2024-06-30", tz="UTC"),
            pd.Timestamp("2024-09-30", tz="UTC"),
            pd.Timestamp("2024-12-31", tz="UTC"),
            pd.Timestamp("2025-03-31", tz="UTC"),
            pd.Timestamp("2025-06-30", tz="UTC"),
            pd.Timestamp("2025-09-30", tz="UTC"),
        ]
        revenues = [82_000.0 + i * 2_500.0 for i in range(len(quarter_dates))]
        incomes = [20_000.0 + i * 700.0 for i in range(len(quarter_dates))]
        assets = [330_000.0 + i * 4_000.0 for i in range(len(quarter_dates))]
        cashflows = [23_000.0 + i * 600.0 for i in range(len(quarter_dates))]
        self._statements = {
            "quarterly_income_stmt": pd.DataFrame(
                {
                    q: [rev, inc]
                    for q, rev, inc in zip(quarter_dates, revenues, incomes, strict=True)
                },
                index=["Total Revenue", "Net Income"],
            ),
            "quarterly_balance_sheet": pd.DataFrame(
                {q: [asset] for q, asset in zip(quarter_dates, assets, strict=True)},
                index=["Total Assets"],
            ),
            "quarterly_cashflow": pd.DataFrame(
                {q: [cf] for q, cf in zip(quarter_dates, cashflows, strict=True)},
                index=["Operating Cash Flow"],
            ),
        }

    def _build_frame(self, symbol: str, rows: int, *, start_price: float) -> pd.DataFrame:
        dates: list[pd.Timestamp] = []
        current = datetime(2023, 1, 2, 16, 0, tzinfo=UTC)
        while len(dates) < rows:
            if current.weekday() < 5:
                dates.append(pd.Timestamp(current))
            current += timedelta(days=1)

        price = start_price
        opens: list[float] = []
        highs: list[float] = []
        lows: list[float] = []
        closes: list[float] = []
        volumes: list[float] = []
        for idx in range(rows):
            drift = 0.08 + self._rng.uniform(-0.8, 0.8) + 0.02 * math.sin(idx / 10.0)
            price = max(2.0, round(price + drift, 2))
            opens.append(round(price - 0.4, 2))
            highs.append(round(price + 0.9, 2))
            lows.append(round(max(0.5, price - 0.9), 2))
            closes.append(price)
            volumes.append(1_500_000.0 + idx * 100.0)

        frame = pd.DataFrame(
            {
                "Open": opens,
                "High": highs,
                "Low": lows,
                "Close": closes,
                "Volume": volumes,
            },
            index=pd.DatetimeIndex(dates, name="Date"),
        )
        frame.columns = pd.MultiIndex.from_tuples([(col, symbol) for col in frame.columns])
        return frame

    def download(self, symbol: str, **kwargs: Any) -> pd.DataFrame:
        _ = kwargs
        return self._frames[symbol]

    def Ticker(self, symbol: str) -> _FakeThreeYearChartTicker:  # noqa: N802
        _ = symbol
        return _FakeThreeYearChartTicker(self._statements)


def _read_png_dimensions(png_path: Path) -> tuple[int, int]:
    raw = png_path.read_bytes()
    assert raw[:8] == _PNG_SIGNATURE
    assert raw[12:16] == b"IHDR"
    width, height = struct.unpack(">II", raw[16:24])
    assert len(raw) > 10_000
    return int(width), int(height)


@pytest.mark.slow
def test_end_to_end_three_year_cli_with_charts(tmp_path: Path) -> None:
    """AC-6/AC-7: 756-day offline CLI pipeline generates reproducible headless comparison PNGs."""
    fake_yf = _FakeThreeYearChartYF(trading_days=756, seed=42)
    provider = YFinanceProvider(yf_client=fake_yf)
    ref_day = date(2026, 12, 12)

    charts_a = tmp_path / "charts_a"
    json_a = tmp_path / "out_a.json"
    csv_a = tmp_path / "out_a.csv"
    stdout_a = io.StringIO()
    stderr_a = io.StringIO()
    code_a = run(
        [
            "--ticker",
            "AAPL",
            "--charts-dir",
            str(charts_a),
            "--output-json",
            str(json_a),
            "--output-csv",
            str(csv_a),
        ],
        stdout=stdout_a,
        stderr=stderr_a,
        provider=provider,
        today_utc=ref_day,
    )

    charts_b = tmp_path / "charts_b"
    json_b = tmp_path / "out_b.json"
    csv_b = tmp_path / "out_b.csv"
    stdout_b = io.StringIO()
    stderr_b = io.StringIO()
    code_b = run(
        [
            "--ticker",
            "AAPL",
            "--charts-dir",
            str(charts_b),
            "--output-json",
            str(json_b),
            "--output-csv",
            str(csv_b),
        ],
        stdout=stdout_b,
        stderr=stderr_b,
        provider=provider,
        today_utc=ref_day,
    )

    assert code_a == 0
    assert code_b == 0
    assert stderr_a.getvalue() == ""
    assert stderr_b.getvalue() == ""
    assert json_a.read_text(encoding="utf-8") == json_b.read_text(encoding="utf-8")
    assert csv_a.read_text(encoding="utf-8") == csv_b.read_text(encoding="utf-8")

    actual_a = charts_a / "aapl_actual_vs_predicted.png"
    metric_a = charts_a / "aapl_metric_comparison.png"
    retained_a = charts_a / "aapl_retained_features.png"
    actual_b = charts_b / "aapl_actual_vs_predicted.png"
    metric_b = charts_b / "aapl_metric_comparison.png"
    retained_b = charts_b / "aapl_retained_features.png"

    assert actual_a.is_file()
    assert metric_a.is_file()
    assert retained_a.is_file()
    assert retained_b.is_file()
    assert _read_png_dimensions(actual_a) == (1500, 825)
    assert _read_png_dimensions(metric_a) == (1500, 1050)
    assert _read_png_dimensions(retained_a) == (1500, 1125)
    assert actual_a.read_bytes() == actual_b.read_bytes()
    assert metric_a.read_bytes() == metric_b.read_bytes()
    assert retained_a.read_bytes() == retained_b.read_bytes()
    assert "matplotlib.pyplot" not in sys.modules

    out_text = stdout_a.getvalue()
    assert "Charts:" in out_text
    assert str(actual_a) in out_text
    assert str(metric_a) in out_text
    assert str(retained_a) in out_text
    assert DISCLAIMER in out_text

    payload = json.loads(json_a.read_text(encoding="utf-8"))
    assert payload["split_sizes"] == {"train": 494, "validation": 105, "test": 107}
    assert payload["feature_selection"]["enabled"] is True
    assert payload["feature_selection"]["retained_count"] < 34
    assert payload["feature_selection"]["dropped_count"] > 0
    assert payload["notice"] == DISCLAIMER
    assert payload["disclaimer"] == DISCLAIMER
