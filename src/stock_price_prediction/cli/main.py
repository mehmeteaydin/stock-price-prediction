"""CLI argument parsing and pipeline orchestration for stock-pred."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from stock_price_prediction.data import load_close_csv
from stock_price_prediction.errors import StockPredictionError
from stock_price_prediction.models import NaiveBaseline
from stock_price_prediction.reporting import (
    format_summary,
    validate_output_path,
    write_json_report,
)
from stock_price_prediction.types import ForecastResult


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for stock-pred."""
    parser = argparse.ArgumentParser(
        prog="stock-pred",
        description="Single-stock next-day closing price forecasting CLI.",
    )
    parser.add_argument(
        "--ticker",
        required=True,
        help="Validated single stock ticker symbol (e.g. AAPL).",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to local historical daily CSV containing Date and Close columns.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional file path for deterministic JSON forecast output.",
    )
    return parser


def run(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Execute the forecasting pipeline and return a process exit code."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        output_path: Path | None = None
        if args.output_json is not None:
            output_path = validate_output_path(Path(args.output_json))

        series = load_close_csv(Path(args.input), args.ticker)
        model = NaiveBaseline().fit(series)
        predicted_close = model.predict_next_close()
        latest = series.records[-1]
        result = ForecastResult(
            ticker=series.ticker,
            last_trading_date=latest.trading_date,
            last_close=latest.close,
            predicted_close=predicted_close,
            model_name=model.MODEL_NAME,
        )

        if output_path is not None:
            write_json_report(result, output_path)
        out.write(format_summary(result))
    except StockPredictionError as exc:
        err.write(f"Error: {exc}\n")
        return 1

    return 0


def main() -> None:
    """Console script entrypoint."""
    raise SystemExit(run())


if __name__ == "__main__":
    main()
