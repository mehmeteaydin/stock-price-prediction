"""Full-only 3-year synthetic feature engineering integration test."""

import math
import random
from datetime import date, timedelta

import pytest

from stock_price_prediction.features import (
    DEFAULT_MACRO_PROXIES,
    FUNDAMENTAL_FEATURE_NAMES,
    MACRO_FEATURE_NAMES,
    TECHNICAL_FEATURE_NAMES,
    TECHNICAL_WARMUP_DAYS,
    build_supervised_dataset,
)
from stock_price_prediction.types import (
    MacroSeries,
    MarketDataset,
    OHLCVRecord,
    PriceRecord,
    QuarterlyStatementSnapshot,
)


def _synthetic_three_year_dataset(
    trading_days: int = 756,
    seed: int = 42,
) -> MarketDataset:
    rng = random.Random(seed)
    dates: list[date] = []
    cur = date(2023, 1, 2)
    while len(dates) < trading_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    price = 150.0
    ohlcv_list: list[OHLCVRecord] = []
    for d in dates:
        price = max(10.0, round(price + rng.uniform(-2.0, 2.15), 2))
        ohlcv_list.append(
            OHLCVRecord(
                trading_date=d,
                open=round(price - 0.5, 2),
                high=round(price + 1.2, 2),
                low=round(max(1.0, price - 1.2), 2),
                close=price,
                volume=float(1_000_000 + rng.randint(0, 500_000)),
            )
        )

    quarter_ends = (
        date(2024, 9, 30),
        date(2024, 12, 31),
        date(2025, 3, 31),
        date(2025, 6, 30),
    )
    statements: list[QuarterlyStatementSnapshot] = []
    for q_idx, q_date in enumerate(quarter_ends):
        statements.append(
            QuarterlyStatementSnapshot(
                statement_name="quarterly_income_stmt",
                period_end=q_date,
                metrics=(
                    ("Net Income", 22_000.0 + q_idx * 1_500.0),
                    ("Total Revenue", 90_000.0 + q_idx * 4_000.0),
                ),
            )
        )
        statements.append(
            QuarterlyStatementSnapshot(
                statement_name="quarterly_balance_sheet",
                period_end=q_date,
                metrics=(("Total Assets", 340_000.0 + q_idx * 5_000.0),),
            )
        )
        statements.append(
            QuarterlyStatementSnapshot(
                statement_name="quarterly_cashflow",
                period_end=q_date,
                metrics=(("Operating Cash Flow", 24_000.0 + q_idx * 1_000.0),),
            )
        )

    macros: list[MacroSeries] = []
    for s_idx, sym in enumerate(DEFAULT_MACRO_PROXIES):
        m_price = 20.0 + s_idx * 15.0
        recs: list[PriceRecord] = []
        for d in dates:
            m_price = max(1.0, round(m_price + rng.uniform(-0.5, 0.55), 3))
            recs.append(PriceRecord(trading_date=d, close=m_price))
        macros.append(MacroSeries(symbol=sym, records=tuple(recs)))

    return MarketDataset(
        ticker="AAPL",
        ohlcv=tuple(ohlcv_list),
        quarterly_statements=tuple(statements),
        macro_series=tuple(macros),
        fetched_utc_date=dates[-1],
    )


@pytest.mark.slow
def test_three_year_synthetic_feature_pipeline_end_to_end() -> None:
    """AC-8: Build 756-day feature pipeline across all 3 families and verify alignment."""
    dataset = _synthetic_three_year_dataset(trading_days=756, seed=42)
    supervised = build_supervised_dataset(dataset)

    expected_rows = 756 - TECHNICAL_WARMUP_DAYS - 1
    assert len(supervised.trading_dates) == expected_rows
    assert len(supervised.features) == expected_rows
    assert len(supervised.targets) == expected_rows

    expected_names = TECHNICAL_FEATURE_NAMES + FUNDAMENTAL_FEATURE_NAMES + MACRO_FEATURE_NAMES
    assert supervised.feature_names == expected_names
    assert len(supervised.feature_groups) == len(expected_names)
    assert supervised.inference_date == dataset.ohlcv[-1].trading_date

    avail_idx = expected_names.index("fund_available")
    # Early rows before first quarter (2024-09-30 + 45d = 2024-11-14) have fund_available == 0.0
    assert supervised.features[0][avail_idx] == pytest.approx(0.0)
    # Later rows after 2024-11-14 have fund_available == 1.0 and finite macro/technical features
    assert supervised.features[-1][avail_idx] == pytest.approx(1.0)
    assert all(math.isfinite(v) for v in supervised.features[-1])
    assert all(math.isfinite(v) for v in supervised.inference_features)
    assert supervised.targets[-1] == pytest.approx(dataset.ohlcv[-1].close)
