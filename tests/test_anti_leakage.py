"""Anti-leakage future perturbation tests across all three feature families."""

import math
from datetime import date, timedelta

from stock_price_prediction.features import DEFAULT_MACRO_PROXIES, build_feature_matrix
from stock_price_prediction.types import (
    MacroSeries,
    MarketDataset,
    OHLCVRecord,
    PriceRecord,
    QuarterlyStatementSnapshot,
)


def _assert_rows_identical(
    rows_a: tuple[tuple[float, ...], ...],
    rows_b: tuple[tuple[float, ...], ...],
) -> None:
    assert len(rows_a) == len(rows_b)
    for row_a, row_b in zip(rows_a, rows_b, strict=True):
        assert len(row_a) == len(row_b)
        for val_a, val_b in zip(row_a, row_b, strict=True):
            if math.isnan(val_a) or math.isnan(val_b):
                assert math.isnan(val_a) and math.isnan(val_b)
            else:
                assert val_a == val_b


def test_future_perturbation_invariance_all_groups() -> None:
    """AC-4: Perturbing OHLCV, quarterly statements, or macro > t leaves <= t identical."""
    dates: list[date] = []
    cur = date(2024, 1, 2)
    while len(dates) < 100:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    cutoff_idx = 75
    cutoff_date = dates[cutoff_idx]

    base_ohlcv = tuple(
        OHLCVRecord(
            trading_date=d,
            open=100.0 + idx,
            high=102.0 + idx,
            low=98.0 + idx,
            close=100.5 + idx * 0.8,
            volume=1_000_000.0 + idx * 5000.0,
        )
        for idx, d in enumerate(dates)
    )
    perturbed_ohlcv = tuple(
        OHLCVRecord(
            trading_date=bar.trading_date,
            open=bar.open * 3.0 if idx > cutoff_idx else bar.open,
            high=bar.high * 3.0 if idx > cutoff_idx else bar.high,
            low=bar.low * 3.0 if idx > cutoff_idx else bar.low,
            close=bar.close * 3.0 if idx > cutoff_idx else bar.close,
            volume=bar.volume * 10.0 if idx > cutoff_idx else bar.volume,
        )
        for idx, bar in enumerate(base_ohlcv)
    )

    early_period = dates[5]
    future_period = cutoff_date + timedelta(days=1)
    base_statements = (
        QuarterlyStatementSnapshot(
            statement_name="quarterly_income_stmt",
            period_end=early_period,
            metrics=(("Total Revenue", 100_000.0), ("Net Income", 20_000.0)),
        ),
        QuarterlyStatementSnapshot(
            statement_name="quarterly_income_stmt",
            period_end=future_period,
            metrics=(("Total Revenue", 110_000.0), ("Net Income", 22_000.0)),
        ),
    )
    perturbed_statements = (
        base_statements[0],
        QuarterlyStatementSnapshot(
            statement_name="quarterly_income_stmt",
            period_end=future_period,
            metrics=(("Total Revenue", 999_999.0), ("Net Income", 888_888.0)),
        ),
    )

    base_macros = tuple(
        MacroSeries(
            symbol=sym,
            records=tuple(
                PriceRecord(trading_date=d, close=20.0 + idx * 0.5) for idx, d in enumerate(dates)
            ),
        )
        for sym in DEFAULT_MACRO_PROXIES
    )
    perturbed_macros = tuple(
        MacroSeries(
            symbol=macro.symbol,
            records=tuple(
                PriceRecord(
                    trading_date=rec.trading_date,
                    close=rec.close * 50.0 if rec.trading_date > cutoff_date else rec.close,
                )
                for rec in macro.records
            ),
        )
        for macro in base_macros
    )

    base_ds = MarketDataset(
        ticker="AAPL",
        ohlcv=base_ohlcv,
        quarterly_statements=base_statements,
        macro_series=base_macros,
        fetched_utc_date=dates[-1],
    )
    perturbed_ds = MarketDataset(
        ticker="AAPL",
        ohlcv=perturbed_ohlcv,
        quarterly_statements=perturbed_statements,
        macro_series=perturbed_macros,
        fetched_utc_date=dates[-1],
    )

    base_matrix = build_feature_matrix(base_ds)
    perturbed_matrix = build_feature_matrix(perturbed_ds)

    prefix_len = sum(1 for d in base_matrix.trading_dates if d <= cutoff_date)
    assert prefix_len > 0
    _assert_rows_identical(base_matrix.rows[:prefix_len], perturbed_matrix.rows[:prefix_len])


def test_gold_and_gasoline_future_perturbation_zero_leakage() -> None:
    """AC-3: Perturbing GC=F or RB=F observations at > t never alters macro rows <= t."""
    dates: list[date] = []
    cur = date(2024, 1, 2)
    while len(dates) < 85:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)
    cutoff_date = dates[68]

    base_ohlcv = tuple(
        OHLCVRecord(
            trading_date=d,
            open=120.0 + idx * 0.4,
            high=121.0 + idx * 0.4,
            low=119.0 + idx * 0.4,
            close=120.5 + idx * 0.4,
            volume=1_000_000.0,
        )
        for idx, d in enumerate(dates)
    )
    statements = (
        QuarterlyStatementSnapshot(
            statement_name="quarterly_income_stmt",
            period_end=dates[10],
            metrics=(("Net Income", 20_000.0), ("Total Revenue", 80_000.0)),
        ),
    )

    def _build_macros(perturb_commodities: bool) -> tuple[MacroSeries, ...]:
        out: list[MacroSeries] = []
        for sym in DEFAULT_MACRO_PROXIES:
            recs: list[PriceRecord] = []
            for idx, d in enumerate(dates):
                if sym in {"GC=F", "RB=F"} and idx < 3:
                    continue
                base_val = 2000.0 + idx if sym == "GC=F" else (2.5 + 0.01 * idx)
                if perturb_commodities and sym in {"GC=F", "RB=F"} and d > cutoff_date:
                    base_val *= 100.0
                recs.append(PriceRecord(trading_date=d, close=base_val))
            out.append(MacroSeries(symbol=sym, records=tuple(recs)))
        return tuple(out)

    base_ds = MarketDataset(
        ticker="AAPL",
        ohlcv=base_ohlcv,
        quarterly_statements=statements,
        macro_series=_build_macros(perturb_commodities=False),
        fetched_utc_date=dates[-1],
    )
    pert_ds = MarketDataset(
        ticker="AAPL",
        ohlcv=base_ohlcv,
        quarterly_statements=statements,
        macro_series=_build_macros(perturb_commodities=True),
        fetched_utc_date=dates[-1],
    )

    base_matrix = build_feature_matrix(base_ds, feature_groups=("macro",))
    pert_matrix = build_feature_matrix(pert_ds, feature_groups=("macro",))

    prefix_len = sum(1 for d in base_matrix.trading_dates if d <= cutoff_date)
    assert prefix_len > 0
    _assert_rows_identical(base_matrix.rows[:prefix_len], pert_matrix.rows[:prefix_len])
