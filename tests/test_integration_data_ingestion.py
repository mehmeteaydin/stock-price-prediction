"""Full-only offline integration test for 3-year mocked yfinance ingestion & caching."""

import io
import json
import random
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from stock_price_prediction.cli.main import run
from stock_price_prediction.data import DEFAULT_MACRO_SYMBOLS, YFinanceProvider, cache_bundle_path
from stock_price_prediction.reporting import DISCLAIMER


class _FakeThreeYearTicker:
    def __init__(self, statements: dict[str, pd.DataFrame]) -> None:
        self.quarterly_income_stmt = statements["quarterly_income_stmt"]
        self.quarterly_balance_sheet = statements["quarterly_balance_sheet"]
        self.quarterly_cashflow = statements["quarterly_cashflow"]

    @property
    def info(self) -> dict[str, Any]:
        raise AssertionError("ticker.info must never be read")


class _FakeThreeYearYF:
    def __init__(self, trading_days: int = 756, seed: int = 42) -> None:
        self.download_calls: int = 0
        self._rng = random.Random(seed)
        self._frames: dict[str, pd.DataFrame] = {
            "AAPL": self._build_frame("AAPL", trading_days, start_price=165.0),
        }
        for idx, sym in enumerate(DEFAULT_MACRO_SYMBOLS):
            self._frames[sym] = self._build_frame(
                sym,
                trading_days,
                start_price=20.0 + idx * 10.0,
            )
        self._statements = {
            "quarterly_income_stmt": pd.DataFrame(
                {
                    pd.Timestamp("2026-06-30", tz="UTC"): [90_000.0, 22_000.0],
                    pd.Timestamp("2026-09-30", tz="UTC"): [95_000.0, 24_000.0],
                },
                index=["Total Revenue", "Net Income"],
            ),
            "quarterly_balance_sheet": pd.DataFrame(
                {
                    pd.Timestamp("2026-09-30", tz="UTC"): [350_000.0],
                },
                index=["Total Assets"],
            ),
            "quarterly_cashflow": pd.DataFrame(
                {
                    pd.Timestamp("2026-09-30", tz="UTC"): [26_000.0],
                },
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
        for _ in range(rows):
            price = max(1.0, round(price + self._rng.uniform(-1.5, 1.6), 2))
            opens.append(round(price - 0.5, 2))
            highs.append(round(price + 1.0, 2))
            lows.append(round(max(0.5, price - 1.0), 2))
            closes.append(price)
            volumes.append(1_200_000.0)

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
        self.download_calls += 1
        assert kwargs["auto_adjust"] is True
        assert kwargs["threads"] is False
        assert kwargs["progress"] is False
        return self._frames[symbol]

    def Ticker(self, symbol: str) -> _FakeThreeYearTicker:  # noqa: N802
        return _FakeThreeYearTicker(self._statements)


@pytest.mark.slow
def test_end_to_end_mocked_three_year_ingestion_and_cache(tmp_path: Path) -> None:
    """AC-8: End-to-end 756-day mocked ingestion across cache miss, cache hit, and refresh."""
    fake_yf = _FakeThreeYearYF(trading_days=756, seed=42)
    provider = YFinanceProvider(yf_client=fake_yf)
    cache_dir = tmp_path / "cache"
    ref_day = date(2026, 12, 12)

    out_miss = tmp_path / "miss.json"
    out_hit = tmp_path / "hit.json"
    out_refresh = tmp_path / "refresh.json"

    # 1. Cache miss: fetches primary + 6 macro proxies (7 download calls) and writes cache
    stdout_miss = io.StringIO()
    code_miss = run(
        [
            "--ticker",
            "AAPL",
            "--cache-dir",
            str(cache_dir),
            "--output-json",
            str(out_miss),
        ],
        stdout=stdout_miss,
        stderr=io.StringIO(),
        provider=provider,
        today_utc=ref_day,
    )
    assert code_miss == 0
    assert fake_yf.download_calls == 7
    cache_file = cache_bundle_path(cache_dir, "AAPL")
    assert cache_file.is_file()
    cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
    cached_symbols = {item["symbol"] for item in cached_payload["macro_series"]}
    assert {"GC=F", "RB=F"}.issubset(cached_symbols)

    # 2. Cache hit: zero additional provider calls, byte-identical JSON
    stdout_hit = io.StringIO()
    code_hit = run(
        [
            "--ticker",
            "AAPL",
            "--cache-dir",
            str(cache_dir),
            "--output-json",
            str(out_hit),
        ],
        stdout=stdout_hit,
        stderr=io.StringIO(),
        provider=provider,
        today_utc=ref_day,
    )
    assert code_hit == 0
    assert fake_yf.download_calls == 7
    assert out_hit.read_text(encoding="utf-8") == out_miss.read_text(encoding="utf-8")
    assert stdout_hit.getvalue() == stdout_miss.getvalue()

    # 3. Refresh cache: bypasses cache and re-fetches (+7 calls)
    code_refresh = run(
        [
            "--ticker",
            "AAPL",
            "--cache-dir",
            str(cache_dir),
            "--refresh-cache",
            "--output-json",
            str(out_refresh),
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        provider=provider,
        today_utc=ref_day,
    )
    assert code_refresh == 0
    assert fake_yf.download_calls == 14
    payload = json.loads(out_refresh.read_text(encoding="utf-8"))
    assert payload["ticker"] == "AAPL"
    assert payload["selected_model"] in {
        "NaiveBaseline",
        "Ridge",
        "HistGradientBoostingRegressor",
        "RandomForest",
        "MLP",
    }
    assert payload["model_name"] == payload["selected_model"]
    assert set(payload["models"].keys()) == {
        "NaiveBaseline",
        "Ridge",
        "HistGradientBoostingRegressor",
        "RandomForest",
        "MLP",
    }
    assert payload["notice"] == DISCLAIMER
    assert payload["disclaimer"] == DISCLAIMER
