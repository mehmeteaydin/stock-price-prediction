"""Unit tests for technical, fundamental, macro, and target-assembly feature builders."""

import math
from datetime import date, timedelta

import pytest

from stock_price_prediction.errors import DataValidationError, InsufficientHistoryError
from stock_price_prediction.features import (
    DEFAULT_MACRO_PROXIES,
    FUNDAMENTAL_FEATURE_NAMES,
    MACRO_FEATURE_NAMES,
    TECHNICAL_FEATURE_NAMES,
    TECHNICAL_WARMUP_DAYS,
    build_feature_matrix,
    build_fundamental_features,
    build_macro_features,
    build_supervised_dataset,
    macro_feature_names,
    validate_macro_proxies,
)
from stock_price_prediction.types import (
    MacroSeries,
    MarketDataset,
    OHLCVRecord,
    PriceRecord,
    QuarterlyStatementSnapshot,
)


def _trading_dates(count: int, start: date = date(2024, 1, 2)) -> tuple[date, ...]:
    dates: list[date] = []
    cur = start
    while len(dates) < count:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)
    return tuple(dates)


def _sample_dataset(rows: int = 80) -> MarketDataset:
    dates = _trading_dates(rows)
    ohlcv = tuple(
        OHLCVRecord(
            trading_date=d,
            open=100.0 + idx,
            high=101.0 + idx,
            low=99.0 + idx,
            close=100.0 + idx * 1.5,
            volume=1_000_000.0 + idx * 1000.0,
        )
        for idx, d in enumerate(dates)
    )
    statements = (
        QuarterlyStatementSnapshot(
            statement_name="quarterly_income_stmt",
            period_end=dates[10],
            metrics=(("Total Revenue", 100_000.0), ("Net Income", 20_000.0)),
        ),
        QuarterlyStatementSnapshot(
            statement_name="quarterly_cashflow",
            period_end=dates[10],
            metrics=(("Operating Cash Flow", 25_000.0),),
        ),
    )
    macros = tuple(
        MacroSeries(
            symbol=sym,
            records=tuple(
                PriceRecord(trading_date=d, close=10.0 + s_idx * 5.0 + idx * 0.25)
                for idx, d in enumerate(dates)
            ),
        )
        for s_idx, sym in enumerate(DEFAULT_MACRO_PROXIES)
    )
    return MarketDataset(
        ticker="AAPL",
        ohlcv=ohlcv,
        quarterly_statements=statements,
        macro_series=macros,
        fetched_utc_date=dates[-1],
    )


def test_technical_indicators_values_and_group_labels() -> None:
    """AC-1: Technical builder computes finite backward-looking indicators and labels group."""
    dataset = _sample_dataset(rows=70)
    matrix = build_feature_matrix(dataset, feature_groups=("technical",))

    assert matrix.feature_names == TECHNICAL_FEATURE_NAMES
    assert len(matrix.feature_groups) == len(TECHNICAL_FEATURE_NAMES)
    assert set(matrix.feature_groups) == {"technical"}
    assert len(matrix.trading_dates) == 70 - TECHNICAL_WARMUP_DAYS
    assert matrix.trading_dates[0] == dataset.ohlcv[TECHNICAL_WARMUP_DAYS].trading_date

    first_row = dict(zip(matrix.feature_names, matrix.rows[0], strict=True))
    assert all(math.isfinite(val) for val in first_row.values())
    assert first_row["tech_close_lag_1"] == pytest.approx(dataset.ohlcv[48].close)
    assert first_row["tech_close_lag_5"] == pytest.approx(dataset.ohlcv[44].close)
    assert first_row["tech_close_lag_10"] == pytest.approx(dataset.ohlcv[39].close)
    expected_sma5 = sum(bar.close for bar in dataset.ohlcv[45:50]) / 5.0
    assert first_row["tech_sma_5"] == pytest.approx(expected_sma5)
    expected_sma50 = sum(bar.close for bar in dataset.ohlcv[0:50]) / 50.0
    assert first_row["tech_sma_50"] == pytest.approx(expected_sma50)
    # Monotonically rising prices -> RSI-14 is 100.0
    assert first_row["tech_rsi_14"] == pytest.approx(100.0)


def test_fundamental_reporting_lag_forward_fill_and_partial_statements() -> None:
    """AC-2: Fundamental features enforce reporting lag, forward-fill, and partial tolerance."""
    dates = (
        date(2025, 2, 10),
        date(2025, 2, 14),  # 45 days after 2024-12-31 -> first quarter becomes visible
        date(2025, 5, 14),  # 44 days after 2025-03-31 -> Q1 2025 NOT yet visible
        date(2025, 5, 15),  # 45 days after 2025-03-31 -> Q1 2025 visible
    )
    statements = (
        QuarterlyStatementSnapshot(
            statement_name="quarterly_income_stmt",
            period_end=date(2024, 12, 31),
            metrics=(("Total Revenue", 100.0), ("Net Income", 25.0)),
        ),
        QuarterlyStatementSnapshot(
            statement_name="quarterly_income_stmt",
            period_end=date(2025, 3, 31),
            metrics=(("Total Revenue", 120.0), ("Net Income", 30.0)),
        ),
    )

    rows = build_fundamental_features(dates, statements, reporting_lag_days=45)
    assert len(rows) == 4
    cols_by_day = [dict(zip(FUNDAMENTAL_FEATURE_NAMES, r, strict=True)) for r in rows]

    # Day 0: before reporting lag -> fund_available == 0.0 and NaN metrics (no back-fill)
    assert cols_by_day[0]["fund_available"] == pytest.approx(0.0)
    assert math.isnan(cols_by_day[0]["fund_revenue"])

    # Day 1 & Day 2: only 2024-12-31 visible; partial statement leaves assets/OCF as NaN
    assert cols_by_day[1]["fund_available"] == pytest.approx(1.0)
    assert cols_by_day[1]["fund_revenue"] == pytest.approx(100.0)
    assert cols_by_day[1]["fund_net_margin"] == pytest.approx(0.25)
    assert math.isnan(cols_by_day[1]["fund_total_assets"])
    assert math.isnan(cols_by_day[1]["fund_revenue_qoq_growth"])
    assert cols_by_day[2]["fund_revenue"] == pytest.approx(100.0)

    # Day 3: 2025-03-31 visible with QoQ growth = (120 - 100) / 100 = 0.20
    assert cols_by_day[3]["fund_revenue"] == pytest.approx(120.0)
    assert cols_by_day[3]["fund_revenue_qoq_growth"] == pytest.approx(0.20)

    matrix = build_feature_matrix(_sample_dataset(rows=70), feature_groups=("fundamental",))
    assert set(matrix.feature_groups) == {"fundamental"}


def test_macro_indicators_forward_only_and_group_labels() -> None:
    """AC-3: Macro indicators align forward-only and compute 5-day changes/returns."""
    dates = _trading_dates(8, start=date(2025, 1, 6))
    # First macro observation starts on dates[1] -> dates[0] must stay NaN (no back-fill)
    macro_series = tuple(
        MacroSeries(
            symbol=sym,
            records=tuple(
                PriceRecord(trading_date=d, close=100.0 + idx * 2.0)
                for idx, d in enumerate(dates)
                if idx >= 1
            ),
        )
        for sym in DEFAULT_MACRO_PROXIES
    )
    rows = build_macro_features(dates, macro_series)
    row0 = dict(zip(MACRO_FEATURE_NAMES, rows[0], strict=True))
    assert math.isnan(row0["macro_tnx_level"])
    assert math.isnan(row0["macro_gspc_return_5d"])

    row6 = dict(zip(MACRO_FEATURE_NAMES, rows[6], strict=True))
    # dates[6] level = 112.0, dates[1] level = 102.0 -> 5d change = 10.0, 5d return = 10 / 102
    assert row6["macro_tnx_level"] == pytest.approx(112.0)
    assert row6["macro_tnx_change_5d"] == pytest.approx(10.0)
    assert row6["macro_gspc_return_5d"] == pytest.approx(10.0 / 102.0)

    matrix = build_feature_matrix(_sample_dataset(rows=70), feature_groups=("macro",))
    assert set(matrix.feature_groups) == {"macro"}


def test_supervised_target_alignment_and_inference_row() -> None:
    """AC-5: Supervised rows pair t with Close[t+1] and expose day T separately for inference."""
    dataset = _sample_dataset(rows=60)
    supervised = build_supervised_dataset(dataset)

    expected_count = 60 - TECHNICAL_WARMUP_DAYS - 1
    assert len(supervised.trading_dates) == expected_count
    assert len(supervised.features) == expected_count
    assert len(supervised.targets) == expected_count

    for idx in range(expected_count):
        assert (
            supervised.trading_dates[idx] == dataset.ohlcv[TECHNICAL_WARMUP_DAYS + idx].trading_date
        )
        assert supervised.targets[idx] == pytest.approx(
            dataset.ohlcv[TECHNICAL_WARMUP_DAYS + idx + 1].close
        )

    assert supervised.inference_date == dataset.ohlcv[-1].trading_date
    assert supervised.inference_date not in supervised.trading_dates
    assert len(supervised.inference_features) == len(supervised.feature_names)


def test_invalid_or_insufficient_inputs_fail_fast() -> None:
    """AC-6: Empty dataset, insufficient history, or unknown feature groups fail fast."""
    base = _sample_dataset(rows=60)

    with pytest.raises(DataValidationError):
        build_feature_matrix(base, feature_groups=())

    with pytest.raises(DataValidationError):
        build_feature_matrix(base, feature_groups=("unknown_group",))

    with pytest.raises(DataValidationError):
        build_feature_matrix(base, feature_groups=("technical", "technical"))

    empty_ds = MarketDataset(
        ticker="AAPL",
        ohlcv=(),
        quarterly_statements=(),
        macro_series=base.macro_series,
        fetched_utc_date=date(2026, 12, 12),
    )
    with pytest.raises(DataValidationError):
        build_feature_matrix(empty_ds)

    short_ds = MarketDataset(
        ticker="AAPL",
        ohlcv=base.ohlcv[:49],
        quarterly_statements=base.quarterly_statements,
        macro_series=base.macro_series,
        fetched_utc_date=base.ohlcv[48].trading_date,
    )
    with pytest.raises(InsufficientHistoryError):
        build_feature_matrix(short_ds, feature_groups=("technical",))

    # 50 rows yields only 1 post-warmup row -> cannot form supervised target + inference row
    exact_50_ds = MarketDataset(
        ticker="AAPL",
        ohlcv=base.ohlcv[:50],
        quarterly_statements=base.quarterly_statements,
        macro_series=base.macro_series,
        fetched_utc_date=base.ohlcv[49].trading_date,
    )
    with pytest.raises(InsufficientHistoryError):
        build_supervised_dataset(exact_50_ds)

    bad_final_bar = OHLCVRecord(
        trading_date=base.ohlcv[-1].trading_date,
        open=base.ohlcv[-1].open,
        high=base.ohlcv[-1].high,
        low=base.ohlcv[-1].low,
        close=0.0,
        volume=base.ohlcv[-1].volume,
    )
    bad_final_ds = MarketDataset(
        ticker="AAPL",
        ohlcv=base.ohlcv[:-1] + (bad_final_bar,),
        quarterly_statements=base.quarterly_statements,
        macro_series=base.macro_series,
        fetched_utc_date=base.fetched_utc_date,
    )
    with pytest.raises(DataValidationError):
        build_feature_matrix(bad_final_ds, feature_groups=("technical",))
    with pytest.raises(DataValidationError):
        build_supervised_dataset(bad_final_ds)


def test_feature_pipeline_determinism() -> None:
    """AC-7: Identical datasets produce bit-for-bit identical feature matrices and targets."""
    dataset = _sample_dataset(rows=80)
    sup_a = build_supervised_dataset(dataset)
    sup_b = build_supervised_dataset(dataset)

    assert sup_a.feature_names == sup_b.feature_names
    assert sup_a.feature_groups == sup_b.feature_groups
    assert sup_a.trading_dates == sup_b.trading_dates
    assert sup_a.targets == sup_b.targets
    assert sup_a.inference_date == sup_b.inference_date
    for row_a, row_b in zip(sup_a.features, sup_b.features, strict=True):
        for val_a, val_b in zip(row_a, row_b, strict=True):
            assert (math.isnan(val_a) and math.isnan(val_b)) or val_a == val_b
    for val_a, val_b in zip(sup_a.inference_features, sup_b.inference_features, strict=True):
        assert (math.isnan(val_a) and math.isnan(val_b)) or val_a == val_b


def test_gold_and_gasoline_macro_features_and_subset_filtering() -> None:
    """AC-2: Gold/Gasoline compute forward-only level + 5d return and support proxy filtering."""
    assert DEFAULT_MACRO_PROXIES == ("^TNX", "^VIX", "^GSPC", "DX-Y.NYB", "GC=F", "RB=F")
    assert len(MACRO_FEATURE_NAMES) == 12
    assert MACRO_FEATURE_NAMES[-4:] == (
        "macro_gold_level",
        "macro_gold_return_5d",
        "macro_gasoline_level",
        "macro_gasoline_return_5d",
    )

    dates = _trading_dates(8)
    series_by_symbol: dict[str, MacroSeries] = {
        sym: MacroSeries(
            symbol=sym,
            records=tuple(PriceRecord(trading_date=d, close=10.0 + i) for i, d in enumerate(dates)),
        )
        for sym in ("^TNX", "^VIX", "^GSPC", "DX-Y.NYB")
    }
    series_by_symbol["GC=F"] = MacroSeries(
        symbol="GC=F",
        records=(
            PriceRecord(trading_date=dates[1], close=2000.0),
            PriceRecord(trading_date=dates[6], close=2100.0),
        ),
    )
    series_by_symbol["RB=F"] = MacroSeries(
        symbol="RB=F",
        records=tuple(
            PriceRecord(trading_date=d, close=2.0 + 0.1 * i) for i, d in enumerate(dates)
        ),
    )

    rows = build_macro_features(dates, tuple(series_by_symbol.values()))
    row0 = dict(zip(MACRO_FEATURE_NAMES, rows[0], strict=True))
    row5 = dict(zip(MACRO_FEATURE_NAMES, rows[5], strict=True))
    row6 = dict(zip(MACRO_FEATURE_NAMES, rows[6], strict=True))

    assert math.isnan(row0["macro_gold_level"])
    assert math.isnan(row5["macro_gold_return_5d"])
    assert row5["macro_gold_level"] == pytest.approx(2000.0)
    assert row6["macro_gold_level"] == pytest.approx(2100.0)
    assert row6["macro_gold_return_5d"] == pytest.approx((2100.0 / 2000.0) - 1.0)
    assert row5["macro_gasoline_level"] == pytest.approx(2.5)
    assert row5["macro_gasoline_return_5d"] == pytest.approx((2.5 / 2.0) - 1.0)

    baseline_proxies = ("^TNX", "^VIX", "^GSPC", "DX-Y.NYB")
    dataset = _sample_dataset(rows=70)
    sup_6 = build_supervised_dataset(dataset, feature_groups=("technical", "macro"))
    sup_4 = build_supervised_dataset(
        dataset,
        feature_groups=("technical", "macro"),
        macro_proxies=baseline_proxies,
    )
    assert sup_6.feature_names == TECHNICAL_FEATURE_NAMES + MACRO_FEATURE_NAMES
    assert sup_4.feature_names == TECHNICAL_FEATURE_NAMES + macro_feature_names(baseline_proxies)
    assert len(sup_6.features[0]) == len(TECHNICAL_FEATURE_NAMES) + 12
    assert len(sup_4.features[0]) == len(TECHNICAL_FEATURE_NAMES) + 8

    with pytest.raises(DataValidationError):
        validate_macro_proxies(())
    with pytest.raises(DataValidationError):
        validate_macro_proxies(("^TNX", "CL=F"))
    with pytest.raises(DataValidationError):
        validate_macro_proxies(("GC=F", "GC=F"))
