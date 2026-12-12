"""Leak-free historical quarterly fundamental indicator builders."""

import math
from collections import defaultdict
from collections.abc import Sequence
from datetime import date, timedelta

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.types import QuarterlyStatementSnapshot

FEATURE_GROUP: str = "fundamental"
DEFAULT_REPORTING_LAG_DAYS: int = 45
SUPPORTED_STATEMENTS: tuple[str, ...] = (
    "quarterly_income_stmt",
    "quarterly_balance_sheet",
    "quarterly_cashflow",
)
FUNDAMENTAL_FEATURE_NAMES: tuple[str, ...] = (
    "fund_available",
    "fund_revenue",
    "fund_net_income",
    "fund_net_margin",
    "fund_operating_cash_flow",
    "fund_total_assets",
    "fund_revenue_qoq_growth",
)

_REVENUE_ALIASES: tuple[str, ...] = ("Total Revenue", "Operating Revenue", "Revenue")
_NET_INCOME_ALIASES: tuple[str, ...] = (
    "Net Income",
    "Net Income Common Stockholders",
    "Net Income Continuous Operations",
)
_OCF_ALIASES: tuple[str, ...] = (
    "Operating Cash Flow",
    "Cash Flow From Continuing Operating Activities",
    "Total Cash From Operating Activities",
)
_ASSETS_ALIASES: tuple[str, ...] = ("Total Assets",)


def _lookup_metric(
    metrics_map: dict[str, float],
    aliases: Sequence[str],
) -> float | None:
    for alias in aliases:
        value = metrics_map.get(alias)
        if value is not None and math.isfinite(value):
            return float(value)
    return None


def build_fundamental_features(
    trading_dates: Sequence[date],
    statements: Sequence[QuarterlyStatementSnapshot],
    *,
    reporting_lag_days: int = DEFAULT_REPORTING_LAG_DAYS,
) -> tuple[tuple[float, ...], ...]:
    """Align dated quarterly statements onto daily trading dates after reporting lag."""
    if not trading_dates:
        raise DataValidationError("Trading dates must not be empty for fundamental alignment.")
    if reporting_lag_days < 0:
        raise DataValidationError("reporting_lag_days must be non-negative.")

    grouped: dict[date, dict[str, float]] = defaultdict(dict)
    for snap in statements:
        target = grouped[snap.period_end]
        for key, val in snap.metrics:
            if key not in target and math.isfinite(val):
                target[key] = float(val)

    # Sort quarterly releases strictly by (available_date, period_end).
    releases: list[tuple[date, dict[str, float]]] = []
    for period_end in sorted(grouped):
        available_on = period_end + timedelta(days=reporting_lag_days)
        releases.append((available_on, grouped[period_end]))

    has_quarter = False
    latest_revenue: float | None = None
    prev_revenue: float | None = None
    latest_net_income: float | None = None
    latest_ocf: float | None = None
    latest_assets: float | None = None

    rel_idx = 0
    rows: list[tuple[float, ...]] = []
    for trading_date in trading_dates:
        while rel_idx < len(releases) and releases[rel_idx][0] <= trading_date:
            metrics_map = releases[rel_idx][1]
            has_quarter = True

            new_revenue = _lookup_metric(metrics_map, _REVENUE_ALIASES)
            if new_revenue is not None:
                if latest_revenue is not None:
                    prev_revenue = latest_revenue
                latest_revenue = new_revenue

            new_net_income = _lookup_metric(metrics_map, _NET_INCOME_ALIASES)
            if new_net_income is not None:
                latest_net_income = new_net_income

            new_ocf = _lookup_metric(metrics_map, _OCF_ALIASES)
            if new_ocf is not None:
                latest_ocf = new_ocf

            new_assets = _lookup_metric(metrics_map, _ASSETS_ALIASES)
            if new_assets is not None:
                latest_assets = new_assets

            rel_idx += 1

        if (
            latest_net_income is not None
            and latest_revenue is not None
            and latest_revenue != 0.0
        ):
            net_margin = latest_net_income / latest_revenue
        else:
            net_margin = math.nan

        if (
            latest_revenue is not None
            and prev_revenue is not None
            and prev_revenue != 0.0
        ):
            qoq_growth = (latest_revenue - prev_revenue) / abs(prev_revenue)
        else:
            qoq_growth = math.nan

        rows.append(
            (
                1.0 if has_quarter else 0.0,
                latest_revenue if latest_revenue is not None else math.nan,
                latest_net_income if latest_net_income is not None else math.nan,
                net_margin,
                latest_ocf if latest_ocf is not None else math.nan,
                latest_assets if latest_assets is not None else math.nan,
                qoq_growth,
            )
        )
    return tuple(rows)
