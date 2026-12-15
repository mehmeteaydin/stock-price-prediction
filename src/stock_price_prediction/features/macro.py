"""Forward-only macroeconomic indicator builders (zero look-ahead)."""

import math
from collections.abc import Sequence
from datetime import date

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.types import MacroSeries, PriceRecord

FEATURE_GROUP: str = "macro"
DEFAULT_MACRO_PROXIES: tuple[str, ...] = (
    "^TNX",
    "^VIX",
    "^GSPC",
    "DX-Y.NYB",
    "GC=F",
    "RB=F",
)
_MACRO_PROXY_SPECS: dict[str, tuple[str, str, str]] = {
    "^TNX": ("macro_tnx_level", "macro_tnx_change_5d", "diff"),
    "^VIX": ("macro_vix_level", "macro_vix_change_5d", "diff"),
    "^GSPC": ("macro_gspc_level", "macro_gspc_return_5d", "return"),
    "DX-Y.NYB": ("macro_dxy_level", "macro_dxy_return_5d", "return"),
    "GC=F": ("macro_gold_level", "macro_gold_return_5d", "return"),
    "RB=F": ("macro_gasoline_level", "macro_gasoline_return_5d", "return"),
}


def validate_macro_proxies(macro_proxies: Sequence[str]) -> tuple[str, ...]:
    """Validate a non-empty, duplicate-free sequence of supported macro proxy tickers."""
    if not macro_proxies:
        raise DataValidationError("At least one macroeconomic proxy must be selected.")
    seen: set[str] = set()
    validated: list[str] = []
    for symbol in macro_proxies:
        if symbol not in _MACRO_PROXY_SPECS:
            raise DataValidationError(
                f"Unknown macroeconomic proxy '{symbol}'. "
                f"Expected subset of {DEFAULT_MACRO_PROXIES}."
            )
        if symbol in seen:
            raise DataValidationError(f"Duplicate macroeconomic proxy '{symbol}' in selection.")
        seen.add(symbol)
        validated.append(symbol)
    return tuple(validated)


def macro_feature_names(
    macro_proxies: Sequence[str] = DEFAULT_MACRO_PROXIES,
) -> tuple[str, ...]:
    """Return ordered feature column names for the selected macroeconomic proxies."""
    selected = validate_macro_proxies(macro_proxies)
    names: list[str] = []
    for symbol in selected:
        level_name, delta_name, _ = _MACRO_PROXY_SPECS[symbol]
        names.extend((level_name, delta_name))
    return tuple(names)


MACRO_FEATURE_NAMES: tuple[str, ...] = macro_feature_names(DEFAULT_MACRO_PROXIES)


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
    if idx < 5 or math.isnan(values[idx]) or math.isnan(values[idx - 5]) or values[idx - 5] == 0.0:
        return math.nan
    return float((values[idx] / values[idx - 5]) - 1.0)


def build_macro_features(
    trading_dates: Sequence[date],
    macro_series: Sequence[MacroSeries],
    *,
    macro_proxies: Sequence[str] = DEFAULT_MACRO_PROXIES,
) -> tuple[tuple[float, ...], ...]:
    """Compute forward-filled daily macro levels and 5-day changes/returns."""
    if not trading_dates:
        raise DataValidationError("Trading dates must not be empty for macro alignment.")
    selected = validate_macro_proxies(macro_proxies)

    by_symbol = {series.symbol: series for series in macro_series}
    missing = [sym for sym in selected if sym not in by_symbol]
    if missing:
        raise DataValidationError(
            f"Missing required macroeconomic proxy series: {', '.join(missing)}."
        )

    aligned_by_symbol = {
        sym: _align_forward_only(trading_dates, by_symbol[sym].records) for sym in selected
    }

    rows: list[tuple[float, ...]] = []
    for idx in range(len(trading_dates)):
        row_values: list[float] = []
        for sym in selected:
            series_values = aligned_by_symbol[sym]
            _, _, delta_kind = _MACRO_PROXY_SPECS[sym]
            delta_val = (
                _diff_5d(series_values, idx)
                if delta_kind == "diff"
                else _return_5d(series_values, idx)
            )
            row_values.extend((series_values[idx], delta_val))
        rows.append(tuple(row_values))
    return tuple(rows)
