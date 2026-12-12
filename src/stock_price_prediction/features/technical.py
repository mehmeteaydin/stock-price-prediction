"""Backward-looking technical indicator builders (zero look-ahead)."""

import math
from collections.abc import Sequence

from stock_price_prediction.errors import DataValidationError, InsufficientHistoryError
from stock_price_prediction.types import OHLCVRecord, PriceSeries

FEATURE_GROUP: str = "technical"
TECHNICAL_WARMUP_DAYS: int = 49

TECHNICAL_FEATURE_NAMES: tuple[str, ...] = (
    "tech_close_lag_1",
    "tech_close_lag_5",
    "tech_close_lag_10",
    "tech_sma_5",
    "tech_sma_20",
    "tech_sma_50",
    "tech_return_1d",
    "tech_return_5d",
    "tech_volatility_10",
    "tech_volatility_20",
    "tech_rsi_14",
    "tech_macd",
    "tech_macd_signal",
    "tech_bb_position_20",
    "tech_volume_ratio_20",
)


def extract_latest_close(series: PriceSeries) -> float:
    """Return the most recent closing price from a validated price series."""
    if not series.records:
        raise DataValidationError("Cannot extract latest close from an empty series.")
    return series.records[-1].close


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _std(values: Sequence[float], mean_val: float) -> float:
    variance = sum((v - mean_val) ** 2 for v in values) / len(values)
    return math.sqrt(max(0.0, variance))


def _ema_series(values: Sequence[float], span: int) -> list[float]:
    alpha = 2.0 / (span + 1.0)
    out: list[float] = [values[0]]
    for idx in range(1, len(values)):
        out.append(alpha * values[idx] + (1.0 - alpha) * out[idx - 1])
    return out


def _rsi_series(closes: Sequence[float], period: int = 14) -> list[float]:
    n = len(closes)
    rsi = [50.0] * n
    if n <= period:
        return rsi

    gains: list[float] = []
    losses: list[float] = []
    for idx in range(1, period + 1):
        delta = closes[idx] - closes[idx - 1]
        gains.append(max(0.0, delta))
        losses.append(max(0.0, -delta))

    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    rsi[period] = _compute_rsi_value(avg_gain, avg_loss)

    for idx in range(period + 1, n):
        delta = closes[idx] - closes[idx - 1]
        gain = max(0.0, delta)
        loss = max(0.0, -delta)
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        rsi[idx] = _compute_rsi_value(avg_gain, avg_loss)
    return rsi


def _compute_rsi_value(avg_gain: float, avg_loss: float) -> float:
    if avg_gain == 0.0 and avg_loss == 0.0:
        return 50.0
    if avg_loss == 0.0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def build_technical_features(ohlcv: Sequence[OHLCVRecord]) -> tuple[tuple[float, ...], ...]:
    """Compute strictly backward-looking technical features for post-warmup rows."""
    if not ohlcv:
        raise DataValidationError("OHLCV sequence must not be empty.")
    if len(ohlcv) <= TECHNICAL_WARMUP_DAYS:
        raise InsufficientHistoryError(
            f"Need at least {TECHNICAL_WARMUP_DAYS + 1} trading days for technical indicators; "
            f"got {len(ohlcv)}."
        )

    closes = [bar.close for bar in ohlcv]
    volumes = [bar.volume for bar in ohlcv]
    if closes[0] <= 0.0 or not math.isfinite(closes[0]):
        raise DataValidationError(
            f"Invalid close price encountered at index 0 ({ohlcv[0].trading_date})."
        )
    returns_1d: list[float] = [0.0]
    for idx in range(1, len(closes)):
        if closes[idx - 1] <= 0.0 or not math.isfinite(closes[idx]):
            raise DataValidationError(
                f"Invalid close price encountered at index {idx} ({ohlcv[idx].trading_date})."
            )
        returns_1d.append((closes[idx] / closes[idx - 1]) - 1.0)

    ema12 = _ema_series(closes, 12)
    ema26 = _ema_series(closes, 26)
    macd = [a - b for a, b in zip(ema12, ema26, strict=True)]
    macd_signal = _ema_series(macd, 9)
    rsi14 = _rsi_series(closes, 14)

    rows: list[tuple[float, ...]] = []
    for idx in range(TECHNICAL_WARMUP_DAYS, len(ohlcv)):
        sma5 = _mean(closes[idx - 4 : idx + 1])
        sma20 = _mean(closes[idx - 19 : idx + 1])
        sma50 = _mean(closes[idx - 49 : idx + 1])
        std20 = _std(closes[idx - 19 : idx + 1], sma20)
        vol10_window = returns_1d[idx - 9 : idx + 1]
        vol20_window = returns_1d[idx - 19 : idx + 1]
        vol10 = _std(vol10_window, _mean(vol10_window))
        vol20 = _std(vol20_window, _mean(vol20_window))
        bb_pos = (closes[idx] - sma20) / (2.0 * std20) if std20 > 0.0 else 0.0
        vol20_mean = _mean(volumes[idx - 19 : idx + 1])
        volume_ratio = volumes[idx] / vol20_mean if vol20_mean > 0.0 else 1.0
        return_5d = (closes[idx] / closes[idx - 5]) - 1.0

        rows.append(
            (
                float(closes[idx - 1]),
                float(closes[idx - 5]),
                float(closes[idx - 10]),
                float(sma5),
                float(sma20),
                float(sma50),
                float(returns_1d[idx]),
                float(return_5d),
                float(vol10),
                float(vol20),
                float(rsi14[idx]),
                float(macd[idx]),
                float(macd_signal[idx]),
                float(bb_pos),
                float(volume_ratio),
            )
        )
    return tuple(rows)
