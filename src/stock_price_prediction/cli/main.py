"""CLI argument parsing and pipeline orchestration for stock-pred."""

import argparse
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import TextIO

from stock_price_prediction.data import (
    MarketDataProvider,
    ingest_market_dataset,
    load_close_csv,
    validate_cache_dir,
)
from stock_price_prediction.errors import DataValidationError, StockPredictionError
from stock_price_prediction.evaluation import (
    DEFAULT_BENCHMARK_ALPHA,
    DEFAULT_MAX_CORRELATION,
    DEFAULT_MIN_VARIANCE,
    MIN_BENCHMARK_RUNS,
    VALID_BENCHMARK_MODES,
    evaluate_and_forecast,
    run_statistical_benchmark,
    validate_benchmark_params,
    validate_filter_thresholds,
)
from stock_price_prediction.features import (
    DEFAULT_MACRO_PROXIES,
    VALID_FEATURE_GROUPS,
    build_supervised_dataset,
    validate_macro_proxies,
)
from stock_price_prediction.models import NaiveBaseline
from stock_price_prediction.reporting import (
    BenchmarkChartPaths,
    ChartPaths,
    format_benchmark_summary,
    format_comparison_summary,
    format_summary,
    validate_charts_dir,
    validate_output_path,
    write_benchmark_charts,
    write_benchmark_csv_report,
    write_benchmark_json_report,
    write_comparison_charts,
    write_comparison_csv_report,
    write_comparison_json_report,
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
        default=None,
        help="Optional path to local historical daily CSV containing Date and Close columns.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional directory for reproducible daily market-data bundle caching.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Bypass any cached market-data bundle and re-fetch from the provider.",
    )
    parser.add_argument(
        "--feature-groups",
        default=",".join(VALID_FEATURE_GROUPS),
        help="Comma-separated feature groups to include (technical,fundamental,macro).",
    )
    parser.add_argument(
        "--macro-proxies",
        default=None,
        help=(
            "Comma-separated macro proxies to include "
            f"(default: {','.join(DEFAULT_MACRO_PROXIES)})."
        ),
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional file path for deterministic JSON forecast output.",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Optional file path for out-of-sample Test predictions CSV output.",
    )
    parser.add_argument(
        "--charts-dir",
        default=None,
        help="Optional directory for headless PNG model comparison charts.",
    )
    parser.add_argument(
        "--no-feature-filter",
        action="store_true",
        help="Disable training-window variance and correlation feature elimination.",
    )
    parser.add_argument(
        "--min-variance",
        type=float,
        default=None,
        help=(
            "Minimum training-window variance to retain a feature "
            f"(default: {DEFAULT_MIN_VARIANCE})."
        ),
    )
    parser.add_argument(
        "--max-correlation",
        type=float,
        default=None,
        help=(
            "Maximum training-window |Pearson r| between kept pairs "
            f"(default: {DEFAULT_MAX_CORRELATION})."
        ),
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=None,
        help=(
            f"Run repeated statistical benchmark & hypothesis tests (N >= {MIN_BENCHMARK_RUNS}, "
            "e.g. 20 or 30)."
        ),
    )
    parser.add_argument(
        "--benchmark-mode",
        choices=VALID_BENCHMARK_MODES,
        default=None,
        help="Repeated benchmark protocol when --benchmark-runs is set (default: walk-forward).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help=(
            "Significance level for benchmark hypothesis tests "
            f"(default: {DEFAULT_BENCHMARK_ALPHA})."
        ),
    )
    return parser


def _parse_feature_groups(raw: str) -> tuple[str, ...]:
    tokens = [part.strip() for part in raw.split(",") if part.strip()]
    if not tokens:
        raise DataValidationError("At least one feature group must be specified.")
    invalid = [token for token in tokens if token not in VALID_FEATURE_GROUPS]
    if invalid:
        raise DataValidationError(
            f"Unknown feature group(s): {', '.join(invalid)}. "
            f"Valid options: {', '.join(VALID_FEATURE_GROUPS)}."
        )
    deduped = tuple(dict.fromkeys(tokens))
    return deduped


def _parse_macro_proxies(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        raise DataValidationError("At least one macroeconomic proxy must be specified.")
    tokens = [part.strip() for part in raw.split(",")]
    return validate_macro_proxies(tokens)


def run(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    provider: MarketDataProvider | None = None,
    today_utc: date | None = None,
) -> int:
    """Execute the forecasting pipeline and return a process exit code."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        json_output_path: Path | None = None
        if args.output_json is not None:
            json_output_path = validate_output_path(Path(args.output_json))

        csv_output_path: Path | None = None
        if args.output_csv is not None:
            csv_output_path = validate_output_path(Path(args.output_csv))

        charts_dir: Path | None = None
        if args.charts_dir is not None:
            charts_dir = validate_charts_dir(Path(args.charts_dir))

        cache_dir: Path | None = None
        if args.cache_dir is not None:
            cache_dir = validate_cache_dir(Path(args.cache_dir))

        if args.input is not None:
            if csv_output_path is not None:
                raise DataValidationError(
                    "--output-csv is only supported on multi-model runs without --input."
                )
            if charts_dir is not None:
                raise DataValidationError(
                    "--charts-dir is only supported on multi-model runs without --input."
                )
            if args.macro_proxies is not None:
                raise DataValidationError(
                    "--macro-proxies is only supported on multi-model runs without --input."
                )
            if (
                args.no_feature_filter
                or args.min_variance is not None
                or args.max_correlation is not None
            ):
                raise DataValidationError(
                    "Feature filtering options are only supported on multi-model runs "
                    "without --input."
                )
            if (
                args.benchmark_runs is not None
                or args.benchmark_mode is not None
                or args.alpha is not None
            ):
                raise DataValidationError(
                    "Benchmark options are only supported on multi-model runs without --input."
                )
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
            if json_output_path is not None:
                write_json_report(result, json_output_path)
            out.write(format_summary(result))
        else:
            feature_groups = _parse_feature_groups(args.feature_groups)
            macro_proxies = (
                _parse_macro_proxies(args.macro_proxies)
                if args.macro_proxies is not None
                else DEFAULT_MACRO_PROXIES
            )
            min_variance = (
                DEFAULT_MIN_VARIANCE if args.min_variance is None else float(args.min_variance)
            )
            max_correlation = (
                DEFAULT_MAX_CORRELATION
                if args.max_correlation is None
                else float(args.max_correlation)
            )
            validate_filter_thresholds(min_variance, max_correlation)
            benchmark_params: tuple[int, str, float] | None = None
            if args.benchmark_runs is None:
                if args.benchmark_mode is not None or args.alpha is not None:
                    raise DataValidationError(
                        "--benchmark-mode and --alpha require --benchmark-runs."
                    )
            else:
                bench_mode = (
                    "walk-forward" if args.benchmark_mode is None else str(args.benchmark_mode)
                )
                bench_alpha = DEFAULT_BENCHMARK_ALPHA if args.alpha is None else float(args.alpha)
                benchmark_params = validate_benchmark_params(
                    args.benchmark_runs, bench_mode, bench_alpha
                )
            dataset = ingest_market_dataset(
                args.ticker,
                provider=provider,
                cache_dir=cache_dir,
                refresh_cache=bool(args.refresh_cache),
                today_utc=today_utc,
            )
            supervised = build_supervised_dataset(
                dataset,
                feature_groups=feature_groups,
                macro_proxies=macro_proxies,
            )
            if benchmark_params is not None:
                n_runs, bench_mode, bench_alpha = benchmark_params
                bench_report = run_statistical_benchmark(
                    supervised,
                    dataset.to_close_series(),
                    n_runs=n_runs,
                    mode=bench_mode,
                    alpha=bench_alpha,
                    enable_feature_filter=not bool(args.no_feature_filter),
                    min_variance=min_variance,
                    max_correlation=max_correlation,
                )
                if json_output_path is not None:
                    write_benchmark_json_report(bench_report, json_output_path)
                if csv_output_path is not None:
                    write_benchmark_csv_report(bench_report, csv_output_path)
                bench_charts: BenchmarkChartPaths | None = None
                if charts_dir is not None:
                    bench_charts = write_benchmark_charts(bench_report, charts_dir)
                out.write(format_benchmark_summary(bench_report, chart_paths=bench_charts))
            else:
                report = evaluate_and_forecast(
                    supervised,
                    dataset.to_close_series(),
                    enable_feature_filter=not bool(args.no_feature_filter),
                    min_variance=min_variance,
                    max_correlation=max_correlation,
                )
                if json_output_path is not None:
                    write_comparison_json_report(report, json_output_path)
                if csv_output_path is not None:
                    write_comparison_csv_report(report, csv_output_path)
                chart_paths: ChartPaths | None = None
                if charts_dir is not None:
                    chart_paths = write_comparison_charts(report, charts_dir)
                out.write(format_comparison_summary(report, chart_paths=chart_paths))
    except StockPredictionError as exc:
        err.write(f"Error: {exc}\n")
        return 1

    return 0


def main() -> None:
    """Console script entrypoint."""
    raise SystemExit(run())


if __name__ == "__main__":
    main()
