"""Forward-only macroeconomic indicator builders (zero look-ahead)."""

import math
from collections.abc import Sequence
from datetime import date

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.types import MacroSeries, PriceRecord

FEATURE_GROUP: str = "macro"
DEFAULT_MACRO_PROXIES: tuple[str, ...] = ("^TNX", "^VIX", "^GSPC", "DX-Y.NYB")
MACRO_FEATURE_NAMES: tuple[str, ...] = (
    "macro_tnx_level",
    "macro_tnx_change_5d",
    "macro_vix_level",
    "macro_vix_change_5d",
    "macro_gspc_level",
    "macro_gspc_return_5d",
    "macro_dxy_level",
    "macro_dxy_return_5d",
)


def _align_forward_only(
    trading_dates: Sequence[date],
    records: Sequence[PriceRecord],
) -> list[float]:
    aligned: list[float] = []
    idx = 0
    latest = math.nan
    for target_date in trading_dates:
        while idx < len(records) and records[idx].trading_date <= target_date:
            latest = float(records[idx].close)
            idx += 1
        aligned.append(latest)
    return aligned


def _diff_5d(values: Sequence[float], idx: int) -> float:
    if idx < 5 or math.isnan(values[idx]) or math.isnan(values[idx - 5]):
        return math.nan
    return float(values[idx] - values[idx - 5])


def _return_5d(values: Sequence[float], idx: int) -> float:
    if (
        idx < 5
        or math.isnan(values[idx])
        or math.isnan(values[idx - 5])
        or values[idx - 5] == 0.0
    ):
        return math.nan
    return float((values[idx] / values[idx - 5]) - 1.0)


def build_macro_features(
    trading_dates: Sequence[date],
    macro_series: Sequence[MacroSeries],
) -> tuple[tuple[float, ...], ...]:
    """Compute forward-filled daily macro levels and 5-day changes/returns."""
    if not trading_dates:
        raise DataValidationError("Trading dates must not be empty for macro alignment.")

    by_symbol = {series.symbol: series for series in macro_series}
    missing = [sym for sym in DEFAULT_MACRO_PROXIES if sym not in by_symbol]
    if missing:
        raise DataValidationError(
            f"Missing required macroeconomic proxy series: {', '.join(missing)}."
        )

    aligned_by_symbol = {
        sym: _align_forward_only(trading_dates, by_symbol[sym].records)
        for sym in DEFAULT_MACRO_PROXIES
    }
    tnx = aligned_by_symbol["^TNX"]
    vix = aligned_by_symbol["^VIX"]
    gspc = aligned_by_symbol["^GSPC"]
    dxy = aligned_by_symbol["DX-Y.NYB"]

    rows: list[tuple[float, ...]] = []
    for idx in range(len(trading_dates)):
        rows.append(
            (
                tnx[idx],
                _diff_5d(tnx, idx),
                vix[idx],
                _diff_5d(vix, idx),
                gspc[idx],
                _return_5d(gspc, idx),
                dxy[idx],
                _return_5d(dxy, idx),
            )
        )
    return tuple(rows)
