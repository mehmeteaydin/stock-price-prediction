"""Pure, leak-free feature engineering organized into three feature families."""

from stock_price_prediction.features.fundamental import (
    DEFAULT_REPORTING_LAG_DAYS,
    FUNDAMENTAL_FEATURE_NAMES,
    SUPPORTED_STATEMENTS,
    build_fundamental_features,
)
from stock_price_prediction.features.macro import (
    DEFAULT_MACRO_PROXIES,
    MACRO_FEATURE_NAMES,
    build_macro_features,
    macro_feature_names,
    validate_macro_proxies,
)
from stock_price_prediction.features.pipeline import (
    VALID_FEATURE_GROUPS,
    build_feature_matrix,
    build_supervised_dataset,
)
from stock_price_prediction.features.technical import (
    TECHNICAL_FEATURE_NAMES,
    TECHNICAL_WARMUP_DAYS,
    build_technical_features,
    extract_latest_close,
)

FEATURE_GROUPS: tuple[str, ...] = ("technical", "fundamental", "macro")

__all__ = [
    "DEFAULT_MACRO_PROXIES",
    "DEFAULT_REPORTING_LAG_DAYS",
    "FEATURE_GROUPS",
    "FUNDAMENTAL_FEATURE_NAMES",
    "MACRO_FEATURE_NAMES",
    "SUPPORTED_STATEMENTS",
    "TECHNICAL_FEATURE_NAMES",
    "TECHNICAL_WARMUP_DAYS",
    "VALID_FEATURE_GROUPS",
    "build_feature_matrix",
    "build_fundamental_features",
    "build_macro_features",
    "build_supervised_dataset",
    "build_technical_features",
    "extract_latest_close",
    "macro_feature_names",
    "validate_macro_proxies",
]
