"""Chronological 70/15/15 Train/Validation/Test dataset splitting."""

import math
from dataclasses import dataclass

from stock_price_prediction.errors import DataValidationError, InsufficientHistoryError

DEFAULT_TRAIN_RATIO: float = 0.70
DEFAULT_VAL_RATIO: float = 0.15
DEFAULT_TEST_RATIO: float = 0.15


@dataclass(frozen=True, slots=True)
class ChronologicalSplit:
    """Contiguous index boundaries for a strict chronological 3-way split."""

    total_rows: int
    train_size: int
    val_size: int
    test_size: int
    train_end: int
    val_end: int


def split_train_val_test(
    n_rows: int,
    *,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
) -> ChronologicalSplit:
    """Compute contiguous Train/Validation/Test boundaries without shuffling."""
    if n_rows < 0:
        raise DataValidationError(f"Row count must be non-negative, got {n_rows}.")
    for label, ratio in (
        ("train_ratio", train_ratio),
        ("val_ratio", val_ratio),
        ("test_ratio", test_ratio),
    ):
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise DataValidationError(f"{label} must be finite and > 0, got {ratio}.")
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-9:
        raise DataValidationError(f"Split ratios must sum to 1.0, got {total_ratio:.6f}.")

    train_size = int(n_rows * train_ratio)
    val_size = int(n_rows * val_ratio)
    test_size = n_rows - train_size - val_size
    if train_size < 2 or val_size < 1 or test_size < 1:
        raise InsufficientHistoryError(
            f"Need enough supervised rows for non-empty 70/15/15 splits "
            f"(train >= 2, val >= 1, test >= 1); got {n_rows} rows -> "
            f"({train_size}, {val_size}, {test_size})."
        )
    train_end = train_size
    val_end = train_size + val_size
    return ChronologicalSplit(
        total_rows=n_rows,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        train_end=train_end,
        val_end=val_end,
    )


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """Single expanding chronological walk-forward fold boundary."""

    fold_index: int
    train_end: int
    test_start: int
    test_end: int


def split_walk_forward(
    n_rows: int,
    n_folds: int,
    *,
    min_train_ratio: float = 0.50,
) -> tuple[WalkForwardFold, ...]:
    """Partition trailing evaluation rows into N contiguous expanding walk-forward folds."""
    if isinstance(n_rows, bool) or n_rows < 0:
        raise DataValidationError(f"Row count must be non-negative, got {n_rows}.")
    if isinstance(n_folds, bool) or n_folds < 5:
        raise DataValidationError(f"n_folds must be an integer >= 5, got {n_folds}.")
    if not math.isfinite(min_train_ratio) or min_train_ratio <= 0.0 or min_train_ratio >= 1.0:
        raise DataValidationError(
            f"min_train_ratio must be finite and in (0, 1), got {min_train_ratio}."
        )

    initial_train = max(int(n_rows * min_train_ratio), 10)
    eval_rows = n_rows - initial_train
    if eval_rows < n_folds:
        raise InsufficientHistoryError(
            f"Need at least {n_folds} trailing evaluation rows after {initial_train} "
            f"initial training rows; got {n_rows} total supervised rows."
        )

    base_size, remainder = divmod(eval_rows, n_folds)
    folds: list[WalkForwardFold] = []
    cursor = initial_train
    for fold_idx in range(n_folds):
        fold_len = base_size + (1 if fold_idx < remainder else 0)
        folds.append(
            WalkForwardFold(
                fold_index=fold_idx,
                train_end=cursor,
                test_start=cursor,
                test_end=cursor + fold_len,
            )
        )
        cursor += fold_len
    return tuple(folds)
