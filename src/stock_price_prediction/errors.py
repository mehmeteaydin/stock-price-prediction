"""Typed exception hierarchy for stock-price-prediction."""


class StockPredictionError(Exception):
    """Base exception for expected domain, data, and reporting failures."""


class DataFetchError(StockPredictionError):
    """Raised when market data cannot be read or fetched from its source."""


class DataValidationError(StockPredictionError):
    """Raised when ticker symbols, schemas, or date/price values are invalid."""


class InsufficientHistoryError(StockPredictionError):
    """Raised when historical market data has too few valid trading days."""


class ReportingError(StockPredictionError):
    """Raised when report validation or serialization fails."""
