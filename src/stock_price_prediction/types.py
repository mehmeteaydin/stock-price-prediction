"""Shared immutable data transfer objects."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True, slots=True)
class PriceRecord:
    """Single validated daily closing-price observation."""

    trading_date: date
    close: float


@dataclass(frozen=True, slots=True)
class PriceSeries:
    """Ordered daily closing-price series for one validated ticker."""

    ticker: str
    records: tuple[PriceRecord, ...]


@dataclass(frozen=True, slots=True)
class OHLCVRecord:
    """Single validated daily split/dividend-adjusted OHLCV bar."""

    trading_date: date
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True, slots=True)
class QuarterlyStatementSnapshot:
    """Dated historical quarterly financial statement metrics."""

    statement_name: str
    period_end: date
    metrics: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class MacroSeries:
    """Ordered daily close series for a single macroeconomic proxy symbol."""

    symbol: str
    records: tuple[PriceRecord, ...]


@dataclass(frozen=True, slots=True)
class MarketDataset:
    """Validated 3-year market, fundamental, and macro dataset for one ticker."""

    ticker: str
    ohlcv: tuple[OHLCVRecord, ...]
    quarterly_statements: tuple[QuarterlyStatementSnapshot, ...]
    macro_series: tuple[MacroSeries, ...]
    fetched_utc_date: date

    def to_close_series(self) -> PriceSeries:
        """Project daily OHLCV bars into a PriceSeries for closing-price models."""
        return PriceSeries(
            ticker=self.ticker,
            records=tuple(
                PriceRecord(trading_date=bar.trading_date, close=bar.close) for bar in self.ohlcv
            ),
        )


@dataclass(frozen=True, slots=True)
class ForecastResult:
    """Next-trading-day closing price forecast produced by a model."""

    ticker: str
    last_trading_date: date
    last_close: float
    predicted_close: float
    model_name: str


@dataclass(frozen=True, slots=True)
class FeatureMatrix:
    """Leak-free engineered feature rows paired with explicit group metadata."""

    ticker: str
    trading_dates: tuple[date, ...]
    feature_names: tuple[str, ...]
    feature_groups: tuple[str, ...]
    rows: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class SupervisedDataset:
    """Supervised t -> Close[t+1] dataset plus the latest day T inference row."""

    ticker: str
    trading_dates: tuple[date, ...]
    feature_names: tuple[str, ...]
    feature_groups: tuple[str, ...]
    features: tuple[tuple[float, ...], ...]
    targets: tuple[float, ...]
    inference_date: date
    inference_features: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    """Point-accuracy and directional evaluation metrics for one split."""

    mae: float
    rmse: float
    mape: float
    directional_accuracy: float


@dataclass(frozen=True, slots=True)
class ModelComparisonEntry:
    """Validation/test evaluation metrics, predictions, and next-day forecast per model."""

    model_name: str
    validation_metrics: EvaluationMetrics
    test_metrics: EvaluationMetrics
    test_predictions: tuple[float, ...]
    predicted_next_close: float


@dataclass(frozen=True, slots=True)
class RetainedFeatureEntry:
    """Surviving engineered feature retained by training-window filtering."""

    name: str
    group: str
    target_abs_correlation: float


@dataclass(frozen=True, slots=True)
class DroppedFeatureEntry:
    """Eliminated engineered feature and training-window drop reason."""

    name: str
    group: str
    reason: str
    correlated_with: str | None = None


@dataclass(frozen=True, slots=True)
class FeatureSelectionSummary:
    """Summary of training-window variance and correlation feature filtering."""

    enabled: bool
    min_variance: float
    max_correlation: float
    total_input_features: int
    retained: tuple[RetainedFeatureEntry, ...]
    dropped: tuple[DroppedFeatureEntry, ...]


@dataclass(frozen=True, slots=True)
class MultiModelForecastReport:
    """Chronological 70/15/15 comparison report and next-day forecast."""

    ticker: str
    last_trading_date: date
    last_close: float
    selected_model: str
    predicted_close: float
    split_sizes: tuple[int, int, int]
    feature_groups: tuple[str, ...]
    test_dates: tuple[date, ...]
    test_actuals: tuple[float, ...]
    models: tuple[ModelComparisonEntry, ...]
    random_state: int
    feature_selection: FeatureSelectionSummary | None = None
