"""Pure, leak-free feature engineering organized into three feature families."""

from stock_price_prediction.features.fundamental import SUPPORTED_STATEMENTS
from stock_price_prediction.features.macro import DEFAULT_MACRO_PROXIES
from stock_price_prediction.features.technical import extract_latest_close

FEATURE_GROUPS: tuple[str, ...] = ("technical", "fundamental", "macro")

__all__ = [
    "DEFAULT_MACRO_PROXIES",
    "FEATURE_GROUPS",
    "SUPPORTED_STATEMENTS",
    "extract_latest_close",
]
