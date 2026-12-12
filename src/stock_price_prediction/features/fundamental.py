"""Fundamental indicator feature descriptors (populated in Spec 0003)."""

FEATURE_GROUP: str = "fundamental"
SUPPORTED_STATEMENTS: tuple[str, ...] = (
    "quarterly_income_stmt",
    "quarterly_balance_sheet",
    "quarterly_cashflow",
)
