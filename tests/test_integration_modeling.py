"""Full-only offline integration test for 3-year 70/15/15 multi-model CLI pipeline."""

import csv
import io
import json
import math
import random
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from stock_price_prediction.cli.main import run
from stock_price_prediction.data import DEFAULT_MACRO_SYMBOLS, YFinanceProvider
from stock_price_prediction.reporting import DISCLAIMER


class _FakeThreeYearModelingTicker:
    def __init__(self, statements: dict[str, pd.DataFrame]) -> None:
        self.quarterly_income_stmt = statements["quarterly_income_stmt"]
        self.quarterly_balance_sheet = statements["quarterly_balance_sheet"]
        self.quarterly_cashflow = statements["quarterly_cashflow"]

    @property
    def info(self) -> dict[str, Any]:
        raise AssertionError("ticker.info must never be read")


class _FakeThreeYearModelingYF:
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

    def Ticker(self, symbol: str) -> _FakeThreeYearModelingTicker:  # noqa: N802
        _ = symbol
        return _FakeThreeYearModelingTicker(self._statements)


@pytest.mark.slow
def test_end_to_end_three_year_multi_model_cli(tmp_path: Path) -> None:
    """AC-8: End-to-end 756-day multi-model 70/15/15 CLI pipeline and deterministic outputs."""
    fake_yf = _FakeThreeYearModelingYF(trading_days=756, seed=42)
    provider = YFinanceProvider(yf_client=fake_yf)
    ref_day = date(2026, 12, 12)

    json_a = tmp_path / "run_a.json"
    csv_a = tmp_path / "run_a.csv"
    stdout_a = io.StringIO()
    stderr_a = io.StringIO()
    code_a = run(
        [
            "--ticker",
            "AAPL",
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

    json_b = tmp_path / "run_b.json"
    csv_b = tmp_path / "run_b.csv"
    stdout_b = io.StringIO()
    stderr_b = io.StringIO()
    code_b = run(
        [
            "--ticker",
            "AAPL",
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
    assert stdout_a.getvalue() == stdout_b.getvalue()
    assert json_a.read_text(encoding="utf-8") == json_b.read_text(encoding="utf-8")
    assert csv_a.read_text(encoding="utf-8") == csv_b.read_text(encoding="utf-8")

    out_text = stdout_a.getvalue()
    assert DISCLAIMER in out_text

    payload = json.loads(json_a.read_text(encoding="utf-8"))
    assert payload["ticker"] == "AAPL"
    assert payload["notice"] == DISCLAIMER
    assert payload["disclaimer"] == DISCLAIMER
    assert payload["feature_groups"] == ["technical", "fundamental", "macro"]
    assert payload["split_sizes"] == {"train": 494, "validation": 105, "test": 107}

    models = payload["models"]
    expected_models = [
        "NaiveBaseline",
        "Ridge",
        "HistGradientBoostingRegressor",
        "RandomForest",
        "MLP",
    ]
    assert list(models.keys()) == expected_models or set(models.keys()) == set(expected_models)
    for model_name in expected_models:
        entry = models[model_name]
        assert math.isfinite(entry["predicted_next_close"])
        for split_name in ("validation", "test"):
            metrics = entry[split_name]
            for metric_key in ("mae", "rmse", "mape", "directional_accuracy"):
                assert math.isfinite(metrics[metric_key])

    best_model = min(
        expected_models,
        key=lambda name: float(models[name]["validation"]["mae"]),
    )
    assert payload["selected_model"] == best_model
    assert payload["model_name"] == best_model

    with csv_a.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["date", "actual_close", *expected_models]
    assert len(rows) == 108  # 1 header + 107 out-of-sample Test dates
    dates_seen = [date.fromisoformat(row[0]) for row in rows[1:]]
    assert dates_seen == sorted(dates_seen)
    assert len(set(dates_seen)) == 107
    for row in rows[1:]:
        for cell in row[1:]:
            assert math.isfinite(float(cell))
