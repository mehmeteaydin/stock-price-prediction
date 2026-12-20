"""CLI tests covering Spec 0001 CSV override and Spec 0002 default ingestion/caching."""

import io
import json
import struct
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

from stock_price_prediction.cli.main import run
from stock_price_prediction.data import DEFAULT_MACRO_SYMBOLS
from stock_price_prediction.errors import DataFetchError
from stock_price_prediction.reporting import DISCLAIMER
from stock_price_prediction.types import (
    MacroSeries,
    MarketDataset,
    OHLCVRecord,
    PriceRecord,
    QuarterlyStatementSnapshot,
)


def _write_sample_csv(path: Path) -> Path:
    path.write_text(
        "Date,Close\n2025-01-02,150.10\n2025-01-03,152.40\n",
        encoding="utf-8",
    )
    return path


class _MockMarketProvider:
    def __init__(
        self,
        *,
        rows: int = 505,
        fail: bool = False,
        varied_macros: bool = False,
    ) -> None:
        self.calls: int = 0
        self._rows = rows
        self._fail = fail
        self._varied_macros = varied_macros

    def fetch_market_dataset(
        self,
        ticker: str,
        *,
        today_utc: date | None = None,
        min_trading_days: int = 500,
    ) -> MarketDataset:
        self.calls += 1
        if self._fail:
            raise DataFetchError(f"Simulated network outage for {ticker}")
        ref_date = today_utc if today_utc is not None else date(2026, 12, 12)
        start = date(2024, 1, 2)
        ohlcv = tuple(
            OHLCVRecord(
                trading_date=start + timedelta(days=i),
                open=180.0 + i * 0.1,
                high=181.0 + i * 0.1,
                low=179.0 + i * 0.1,
                close=180.5 + i * 0.1,
                volume=1_000_000.0,
            )
            for i in range(self._rows)
        )
        macros_list: list[MacroSeries] = []
        for s_idx, sym in enumerate(DEFAULT_MACRO_SYMBOLS):
            if self._varied_macros:
                recs = tuple(
                    PriceRecord(
                        trading_date=start + timedelta(days=i),
                        close=(
                            2000.0 + ((i % 7) - 3) * 8.0 + i * 0.15
                            if sym in {"GC=F", "RB=F"}
                            else 20.0 + s_idx + (i % 5) * 0.2
                        ),
                    )
                    for i in range(self._rows)
                )
            else:
                recs = (PriceRecord(trading_date=start, close=20.0),)
            macros_list.append(MacroSeries(symbol=sym, records=recs))
        macros = tuple(macros_list)
        statements = (
            QuarterlyStatementSnapshot(
                statement_name="quarterly_income_stmt",
                period_end=date(2026, 9, 30),
                metrics=(("Total Revenue", 100_000.0),),
            ),
        )
        return MarketDataset(
            ticker=ticker,
            ohlcv=ohlcv,
            quarterly_statements=statements,
            macro_series=macros,
            fetched_utc_date=ref_date,
        )


def test_valid_ticker_produces_naive_forecast(tmp_path: Path) -> None:
    """Valid ticker + ascending CSV prints summary with NaiveBaseline forecast and exits 0."""
    csv_path = _write_sample_csv(tmp_path / "aapl.csv")
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run(["--ticker", "AAPL", "--input", str(csv_path)], stdout=stdout, stderr=stderr)

    assert code == 0
    assert stderr.getvalue() == ""
    output = stdout.getvalue()
    assert "Ticker: AAPL" in output
    assert "Last trading date: 2025-01-03" in output
    assert "Last close: 152.40" in output
    assert "Predicted next close: 152.40" in output
    assert "Model: NaiveBaseline" in output
    assert DISCLAIMER in output


def test_cli_default_yfinance_ingestion_without_input(tmp_path: Path) -> None:
    """AC-4: Default CLI without --input runs 70/15/15 evaluation and multi-model output."""
    provider = _MockMarketProvider(rows=505)
    out_json = tmp_path / "forecast.json"
    out_csv = tmp_path / "trajectories.csv"
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run(
        [
            "--ticker",
            "AAPL",
            "--output-json",
            str(out_json),
            "--output-csv",
            str(out_csv),
        ],
        stdout=stdout,
        stderr=stderr,
        provider=provider,
        today_utc=date(2026, 12, 12),
    )

    assert code == 0
    assert provider.calls == 1
    assert stderr.getvalue() == ""
    out_text = stdout.getvalue()
    assert "Ticker: AAPL" in out_text
    assert "NaiveBaseline:" in out_text
    assert "Ridge:" in out_text
    assert "HistGradientBoostingRegressor:" in out_text
    assert "RandomForest:" in out_text
    assert "MLP:" in out_text
    assert DISCLAIMER in out_text

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["ticker"] == "AAPL"
    assert payload["notice"] == DISCLAIMER
    assert payload["disclaimer"] == DISCLAIMER
    assert payload["selected_model"] in {
        "NaiveBaseline",
        "Ridge",
        "HistGradientBoostingRegressor",
        "RandomForest",
        "MLP",
    }
    assert payload["model_name"] == payload["selected_model"]
    assert payload["predicted_close"] == pytest.approx(
        payload["models"][payload["selected_model"]]["predicted_next_close"]
    )
    assert sum(payload["split_sizes"].values()) == 455
    assert out_csv.is_file()


def test_cli_feature_groups_ablation_and_input_override(tmp_path: Path) -> None:
    """AC-4: --feature-groups filters groups cleanly while --input preserves Spec 0001 CSV mode."""
    provider = _MockMarketProvider(rows=505)
    out_json = tmp_path / "ablation.json"
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run(
        [
            "--ticker",
            "AAPL",
            "--feature-groups",
            "technical,macro",
            "--output-json",
            str(out_json),
        ],
        stdout=stdout,
        stderr=stderr,
        provider=provider,
        today_utc=date(2026, 12, 12),
    )

    assert code == 0
    assert "Feature groups: technical, macro" in stdout.getvalue()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["feature_groups"] == ["technical", "macro"]

    csv_path = _write_sample_csv(tmp_path / "csv_override.csv")
    csv_json = tmp_path / "csv_override.json"
    csv_stdout = io.StringIO()
    code_csv = run(
        ["--ticker", "MSFT", "--input", str(csv_path), "--output-json", str(csv_json)],
        stdout=csv_stdout,
        stderr=io.StringIO(),
        provider=provider,
    )
    assert code_csv == 0
    assert provider.calls == 1
    assert "Model: NaiveBaseline" in csv_stdout.getvalue()
    assert json.loads(csv_json.read_text(encoding="utf-8"))["model_name"] == "NaiveBaseline"


def test_cli_input_csv_override_skips_provider(tmp_path: Path) -> None:
    """AC-2: Passing --input preserves Spec 0001 CSV behavior without calling provider."""
    csv_path = _write_sample_csv(tmp_path / "msft.csv")
    provider = _MockMarketProvider(rows=505)
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run(
        ["--ticker", "MSFT", "--input", str(csv_path)],
        stdout=stdout,
        stderr=stderr,
        provider=provider,
    )

    assert code == 0
    assert provider.calls == 0
    assert "Last close: 152.40" in stdout.getvalue()


def test_malformed_ticker_cli_error(tmp_path: Path) -> None:
    """Malformed ticker exits non-zero with concise stderr message and no traceback."""
    csv_path = _write_sample_csv(tmp_path / "aapl.csv")
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run(["--ticker", "../AAPL", "--input", str(csv_path)], stdout=stdout, stderr=stderr)

    assert code != 0
    assert stdout.getvalue() == ""
    err_text = stderr.getvalue()
    assert err_text.startswith("Error:")
    assert "Traceback" not in err_text


def test_invalid_history_cli_error(tmp_path: Path) -> None:
    """Insufficient or invalid CSV exits non-zero with concise stderr message."""
    csv_path = tmp_path / "short.csv"
    csv_path.write_text("Date,Close\n2025-01-02,150.10\n", encoding="utf-8")
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run(["--ticker", "AAPL", "--input", str(csv_path)], stdout=stdout, stderr=stderr)

    assert code != 0
    assert stdout.getvalue() == ""
    err_text = stderr.getvalue()
    assert err_text.startswith("Error:")
    assert "Traceback" not in err_text


def test_missing_ticker_arg_fails() -> None:
    """Omitting required --ticker fails cleanly via stock-pred CLI without traceback."""
    stock_pred = Path(sys.executable).parent / "stock-pred"
    proc = subprocess.run(
        [str(stock_pred)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "--ticker" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_cli_provider_failure_concise_stderr() -> None:
    """AC-5: Provider fetch failure prints concise Error on stderr and exits non-zero."""
    provider = _MockMarketProvider(fail=True)
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run(
        ["--ticker", "AAPL"],
        stdout=stdout,
        stderr=stderr,
        provider=provider,
        today_utc=date(2026, 12, 12),
    )

    assert code != 0
    assert stdout.getvalue() == ""
    err_text = stderr.getvalue()
    assert err_text.startswith("Error:")
    assert "Simulated network outage" in err_text
    assert "Traceback" not in err_text


def test_cli_writes_deterministic_json(tmp_path: Path) -> None:
    """Identical CLI inputs produce byte-identical JSON output files."""
    csv_path = _write_sample_csv(tmp_path / "nvda.csv")
    json_a = tmp_path / "out_a.json"
    json_b = tmp_path / "out_b.json"

    code_a = run(
        ["--ticker", "NVDA", "--input", str(csv_path), "--output-json", str(json_a)],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    code_b = run(
        ["--ticker", "NVDA", "--input", str(csv_path), "--output-json", str(json_b)],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )

    assert code_a == 0
    assert code_b == 0
    raw_a = json_a.read_text(encoding="utf-8")
    raw_b = json_b.read_text(encoding="utf-8")
    assert raw_a == raw_b
    payload = json.loads(raw_a)
    assert payload["ticker"] == "NVDA"
    assert payload["predicted_close"] == pytest.approx(152.40)
    assert payload["notice"] == DISCLAIMER


def test_output_path_traversal_cli_error(tmp_path: Path) -> None:
    """Directory traversal ('..') in --output-json fails before writing any file."""
    csv_path = _write_sample_csv(tmp_path / "aapl.csv")
    unsafe_target = tmp_path / "nested" / ".." / "leak.json"
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run(
        [
            "--ticker",
            "AAPL",
            "--input",
            str(csv_path),
            "--output-json",
            str(unsafe_target),
        ],
        stdout=stdout,
        stderr=stderr,
    )

    assert code != 0
    assert stdout.getvalue() == ""
    assert not (tmp_path / "leak.json").exists()
    err_text = stderr.getvalue()
    assert err_text.startswith("Error:")
    assert "Traceback" not in err_text


def test_cli_cache_dir_traversal_error(tmp_path: Path) -> None:
    """AC-7: Directory traversal ('..') in --cache-dir fails before calling provider or writing."""
    unsafe_cache = tmp_path / "nested" / ".." / "escape_cache"
    provider = _MockMarketProvider(rows=505)
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run(
        ["--ticker", "AAPL", "--cache-dir", str(unsafe_cache)],
        stdout=stdout,
        stderr=stderr,
        provider=provider,
        today_utc=date(2026, 12, 12),
    )

    assert code != 0
    assert provider.calls == 0
    assert not (tmp_path / "escape_cache").exists()
    err_text = stderr.getvalue()
    assert err_text.startswith("Error:")
    assert "Traceback" not in err_text


def test_cli_rejects_invalid_model_eval_or_output_inputs(tmp_path: Path) -> None:
    """AC-6: Invalid --feature-groups, --output-csv misuse, and short history fail fast."""
    provider = _MockMarketProvider(rows=505)

    # 1. Unknown feature group fails before hitting provider
    err_group = io.StringIO()
    code_group = run(
        ["--ticker", "AAPL", "--feature-groups", "technical,sentiment"],
        stdout=io.StringIO(),
        stderr=err_group,
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_group != 0
    assert provider.calls == 0
    assert err_group.getvalue().startswith("Error:")
    assert "Traceback" not in err_group.getvalue()

    # 2. Traversal in --output-csv fails before hitting provider
    unsafe_csv = tmp_path / "nested" / ".." / "escape.csv"
    err_csv = io.StringIO()
    code_csv = run(
        ["--ticker", "AAPL", "--output-csv", str(unsafe_csv)],
        stdout=io.StringIO(),
        stderr=err_csv,
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_csv != 0
    assert provider.calls == 0
    assert not (tmp_path / "escape.csv").exists()
    assert err_csv.getvalue().startswith("Error:")

    # 3. --output-csv rejected when --input is used
    csv_in = _write_sample_csv(tmp_path / "in.csv")
    err_combo = io.StringIO()
    code_combo = run(
        ["--ticker", "AAPL", "--input", str(csv_in), "--output-csv", str(tmp_path / "ok.csv")],
        stdout=io.StringIO(),
        stderr=err_combo,
        provider=provider,
    )
    assert code_combo != 0
    assert not (tmp_path / "ok.csv").exists()
    assert err_combo.getvalue().startswith("Error:")

    # 4. Short history (54 OHLCV rows -> 4 supervised rows < 7 required) fails fast
    short_provider = _MockMarketProvider(rows=54)
    err_short = io.StringIO()
    code_short = run(
        ["--ticker", "AAPL"],
        stdout=io.StringIO(),
        stderr=err_short,
        provider=short_provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_short != 0
    assert err_short.getvalue().startswith("Error:")
    assert "Traceback" not in err_short.getvalue()


def test_cli_charts_dir_writes_both_pngs_and_omitting_writes_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-3: --charts-dir creates ticker-prefixed PNGs and prints paths; omitting writes none."""
    provider = _MockMarketProvider(rows=505)
    no_chart_dir = tmp_path / "no_charts"
    no_chart_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(no_chart_dir)
    plain_stdout = io.StringIO()
    code_plain = run(
        ["--ticker", "AAPL"],
        stdout=plain_stdout,
        stderr=io.StringIO(),
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_plain == 0
    assert "Charts:" not in plain_stdout.getvalue()
    assert list(no_chart_dir.rglob("*.png")) == []

    charts_dir = tmp_path / "charts_out"
    stdout = io.StringIO()
    stderr = io.StringIO()
    code_charts = run(
        ["--ticker", "AAPL", "--charts-dir", str(charts_dir)],
        stdout=stdout,
        stderr=stderr,
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_charts == 0
    assert stderr.getvalue() == ""
    actual_png = charts_dir / "aapl_actual_vs_predicted.png"
    metric_png = charts_dir / "aapl_metric_comparison.png"
    assert actual_png.is_file()
    assert metric_png.is_file()
    assert actual_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert metric_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    out_text = stdout.getvalue()
    assert "Charts:" in out_text
    assert str(actual_png) in out_text
    assert str(metric_png) in out_text
    assert DISCLAIMER in out_text


def test_cli_charts_dir_rejects_traversal_file_target_and_input_combo(tmp_path: Path) -> None:
    """AC-4: Unsafe --charts-dir, regular file target, and --input conflict fail fast."""
    provider = _MockMarketProvider(rows=505)

    unsafe_dir = tmp_path / "nested" / ".." / "escape_charts"
    err_traversal = io.StringIO()
    code_traversal = run(
        ["--ticker", "AAPL", "--charts-dir", str(unsafe_dir)],
        stdout=io.StringIO(),
        stderr=err_traversal,
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_traversal != 0
    assert provider.calls == 0
    assert not (tmp_path / "escape_charts").exists()
    assert err_traversal.getvalue().startswith("Error:")
    assert "Traceback" not in err_traversal.getvalue()

    regular_file = tmp_path / "occupied.txt"
    regular_file.write_text("file", encoding="utf-8")
    err_file = io.StringIO()
    code_file = run(
        ["--ticker", "AAPL", "--charts-dir", str(regular_file)],
        stdout=io.StringIO(),
        stderr=err_file,
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_file != 0
    assert provider.calls == 0
    assert err_file.getvalue().startswith("Error:")

    csv_in = _write_sample_csv(tmp_path / "in.csv")
    err_combo = io.StringIO()
    code_combo = run(
        [
            "--ticker",
            "AAPL",
            "--input",
            str(csv_in),
            "--charts-dir",
            str(tmp_path / "combo_charts"),
        ],
        stdout=io.StringIO(),
        stderr=err_combo,
        provider=provider,
    )
    assert code_combo != 0
    assert provider.calls == 0
    assert not (tmp_path / "combo_charts").exists()
    assert err_combo.getvalue().startswith("Error:")


def test_cli_macro_proxies_before_after_comparison_and_validation(tmp_path: Path) -> None:
    """AC-5/AC-6: CLI compares 4-proxy baseline vs 6-proxy default and rejects invalid proxies."""
    provider = _MockMarketProvider(rows=505, varied_macros=True)
    cache_dir = tmp_path / "cache"
    out_6a = tmp_path / "m6_a.json"
    out_6b = tmp_path / "m6_b.json"
    out_4 = tmp_path / "m4.json"

    # 1. Default 6-macro runs twice -> cache hit + deterministic output
    code_6a = run(
        ["--ticker", "AAPL", "--cache-dir", str(cache_dir), "--output-json", str(out_6a)],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    code_6b = run(
        ["--ticker", "AAPL", "--cache-dir", str(cache_dir), "--output-json", str(out_6b)],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_6a == 0
    assert code_6b == 0
    assert provider.calls == 1
    raw_6a = out_6a.read_text(encoding="utf-8")
    assert raw_6a == out_6b.read_text(encoding="utf-8")

    # 2. Baseline 4-macro comparison reuses cached dataset and changes ML forecasts/metrics
    code_4 = run(
        [
            "--ticker",
            "AAPL",
            "--cache-dir",
            str(cache_dir),
            "--macro-proxies",
            "^TNX,^VIX,^GSPC,DX-Y.NYB",
            "--output-json",
            str(out_4),
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_4 == 0
    assert provider.calls == 1
    raw_4 = out_4.read_text(encoding="utf-8")
    assert raw_4 != raw_6a
    assert json.loads(raw_4)["models"] != json.loads(raw_6a)["models"]

    # 3. Invalid, empty-segment, duplicate, and --input + --macro-proxies fail before provider
    for bad_macro in ("INVALID", "", "   ", "^TNX,,^VIX", "^TNX,^TNX"):
        err_bad = io.StringIO()
        code_bad = run(
            ["--ticker", "AAPL", "--macro-proxies", bad_macro],
            stdout=io.StringIO(),
            stderr=err_bad,
            provider=provider,
            today_utc=date(2026, 12, 12),
        )
        assert code_bad != 0
        assert provider.calls == 1
        assert err_bad.getvalue().startswith("Error:")
        assert "Traceback" not in err_bad.getvalue()

    csv_in = _write_sample_csv(tmp_path / "in.csv")
    err_input = io.StringIO()
    code_input = run(
        ["--ticker", "AAPL", "--input", str(csv_in), "--macro-proxies", "^TNX"],
        stdout=io.StringIO(),
        stderr=err_input,
        provider=provider,
    )
    assert code_input != 0
    assert provider.calls == 1
    assert err_input.getvalue().startswith("Error:")
    assert "Traceback" not in err_input.getvalue()


def test_cli_feature_filter_before_after_charts_and_validation(tmp_path: Path) -> None:
    """AC-3, AC-4, AC-5, AC-6: Default filter vs --no-feature-filter, 3rd PNG, and validation."""
    provider = _MockMarketProvider(rows=505, varied_macros=True)
    cache_dir = tmp_path / "cache"
    charts_filtered = tmp_path / "charts_filtered"
    charts_filtered_2 = tmp_path / "charts_filtered_2"
    charts_unfiltered = tmp_path / "charts_unfiltered"
    out_filtered = tmp_path / "filtered.json"
    out_filtered_2 = tmp_path / "filtered_2.json"
    out_unfiltered = tmp_path / "unfiltered.json"

    stdout_f1 = io.StringIO()
    code_f1 = run(
        [
            "--ticker",
            "AAPL",
            "--cache-dir",
            str(cache_dir),
            "--output-json",
            str(out_filtered),
            "--charts-dir",
            str(charts_filtered),
        ],
        stdout=stdout_f1,
        stderr=io.StringIO(),
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    code_f2 = run(
        [
            "--ticker",
            "AAPL",
            "--cache-dir",
            str(cache_dir),
            "--output-json",
            str(out_filtered_2),
            "--charts-dir",
            str(charts_filtered_2),
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_f1 == 0
    assert code_f2 == 0
    assert provider.calls == 1

    retained_png = charts_filtered / "aapl_retained_features.png"
    retained_png_2 = charts_filtered_2 / "aapl_retained_features.png"
    assert (charts_filtered / "aapl_actual_vs_predicted.png").is_file()
    assert (charts_filtered / "aapl_metric_comparison.png").is_file()
    assert retained_png.is_file()
    png_bytes = retained_png.read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", png_bytes[16:24]) == (1500, 1125)
    assert png_bytes == retained_png_2.read_bytes()

    stdout_text = stdout_f1.getvalue()
    assert "Feature filter:" in stdout_text
    assert "Retained features:" in stdout_text
    assert "Dropped features:" in stdout_text
    assert "|r|=" in stdout_text
    assert "low_variance" in stdout_text or "high_correlation" in stdout_text
    assert f"retained_features={retained_png}" in stdout_text

    # Before/after comparison with --no-feature-filter on identical cached dataset
    stdout_unf = io.StringIO()
    code_unf = run(
        [
            "--ticker",
            "AAPL",
            "--no-feature-filter",
            "--cache-dir",
            str(cache_dir),
            "--output-json",
            str(out_unfiltered),
            "--charts-dir",
            str(charts_unfiltered),
        ],
        stdout=stdout_unf,
        stderr=io.StringIO(),
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert "Dropped features: none" in stdout_unf.getvalue()
    assert code_unf == 0
    assert provider.calls == 1
    assert (charts_unfiltered / "aapl_retained_features.png").is_file()

    raw_f1 = out_filtered.read_text(encoding="utf-8")
    assert raw_f1 == out_filtered_2.read_text(encoding="utf-8")
    payload_f = json.loads(raw_f1)
    payload_u = json.loads(out_unfiltered.read_text(encoding="utf-8"))
    assert payload_f["feature_selection"]["enabled"] is True
    assert (
        payload_f["feature_selection"]["retained_count"]
        < payload_f["feature_selection"]["total_input_features"]
    )
    assert payload_f["feature_selection"]["dropped_count"] > 0
    assert payload_u["feature_selection"]["enabled"] is False
    assert (
        payload_u["feature_selection"]["retained_count"]
        == payload_u["feature_selection"]["total_input_features"]
    )
    assert payload_u["feature_selection"]["dropped_count"] == 0

    # Pre-ingestion validation: invalid bounds, non-finite values, and --input combos
    for bad_args in (
        ["--ticker", "AAPL", "--min-variance", "-0.1"],
        ["--ticker", "AAPL", "--min-variance", "nan"],
        ["--ticker", "AAPL", "--min-variance", "inf"],
        ["--ticker", "AAPL", "--max-correlation", "0"],
        ["--ticker", "AAPL", "--max-correlation", "1.5"],
        ["--ticker", "AAPL", "--max-correlation", "nan"],
        ["--ticker", "AAPL", "--max-correlation", "inf"],
    ):
        err_bad = io.StringIO()
        code_bad = run(
            bad_args,
            stdout=io.StringIO(),
            stderr=err_bad,
            provider=provider,
            today_utc=date(2026, 12, 12),
        )
        assert code_bad != 0
        assert provider.calls == 1
        assert err_bad.getvalue().startswith("Error:")
        assert "Traceback" not in err_bad.getvalue()

    csv_in = _write_sample_csv(tmp_path / "filter_combo.csv")
    for input_combo in (
        ["--ticker", "AAPL", "--input", str(csv_in), "--no-feature-filter"],
        ["--ticker", "AAPL", "--input", str(csv_in), "--min-variance", "1e-6"],
        ["--ticker", "AAPL", "--input", str(csv_in), "--max-correlation", "0.9"],
    ):
        err_combo = io.StringIO()
        code_combo = run(
            input_combo,
            stdout=io.StringIO(),
            stderr=err_combo,
            provider=provider,
        )
        assert code_combo != 0
        assert provider.calls == 1
        assert err_combo.getvalue().startswith("Error:")
        assert "Traceback" not in err_combo.getvalue()

    # Excessive variance threshold drops all features cleanly without traceback
    err_all_drop = io.StringIO()
    code_all_drop = run(
        ["--ticker", "AAPL", "--cache-dir", str(cache_dir), "--min-variance", "1e12"],
        stdout=io.StringIO(),
        stderr=err_all_drop,
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_all_drop != 0
    assert err_all_drop.getvalue().startswith("Error:")
    assert "Traceback" not in err_all_drop.getvalue()


def test_cli_statistical_benchmark_modes_charts_and_validation(tmp_path: Path) -> None:
    """AC-4, AC-5, AC-6: Benchmark CLI modes, charts, filter passthrough, and fail-fast guards."""
    provider = _MockMarketProvider(rows=505, varied_macros=True)
    cache_dir = tmp_path / "bench_cache"
    wf_json = tmp_path / "wf.json"
    wf_csv = tmp_path / "wf.csv"
    wf_charts = tmp_path / "wf_charts"
    ms_json = tmp_path / "ms.json"

    wf_out = io.StringIO()
    code_wf = run(
        [
            "--ticker",
            "AAPL",
            "--cache-dir",
            str(cache_dir),
            "--benchmark-runs",
            "5",
            "--benchmark-mode",
            "walk-forward",
            "--alpha",
            "0.05",
            "--output-json",
            str(wf_json),
            "--output-csv",
            str(wf_csv),
            "--charts-dir",
            str(wf_charts),
        ],
        stdout=wf_out,
        stderr=io.StringIO(),
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_wf == 0
    assert provider.calls == 1
    assert "Friedman omnibus test:" in wf_out.getvalue()
    assert "model_distributions=" in wf_out.getvalue()
    assert "hypothesis_matrix=" in wf_out.getvalue()
    assert (wf_charts / "aapl_model_distributions.png").is_file()
    assert (wf_charts / "aapl_hypothesis_matrix.png").is_file()
    assert "matplotlib.pyplot" not in sys.modules

    wf_payload = json.loads(wf_json.read_text(encoding="utf-8"))
    assert wf_payload["mode"] == "walk-forward"
    assert wf_payload["n_runs"] == 5
    assert wf_payload["feature_filter"]["enabled"] is True
    assert set(wf_payload["models"].keys()) == {
        "NaiveBaseline",
        "Ridge",
        "HistGradientBoostingRegressor",
        "RandomForest",
        "MLP",
    }
    assert wf_csv.is_file()

    # Multi-seed with --no-feature-filter verifies passthrough & omitting --charts-dir writes none
    code_ms = run(
        [
            "--ticker",
            "AAPL",
            "--cache-dir",
            str(cache_dir),
            "--benchmark-runs",
            "5",
            "--benchmark-mode",
            "multi-seed",
            "--no-feature-filter",
            "--output-json",
            str(ms_json),
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        provider=provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_ms == 0
    assert provider.calls == 1
    ms_payload = json.loads(ms_json.read_text(encoding="utf-8"))
    assert ms_payload["mode"] == "multi-seed"
    assert ms_payload["feature_filter"]["enabled"] is False

    # Pre-ingestion validation errors never call provider
    for bad_args in (
        ["--ticker", "AAPL", "--benchmark-runs", "4"],
        ["--ticker", "AAPL", "--benchmark-runs", "5", "--alpha", "0"],
        ["--ticker", "AAPL", "--benchmark-runs", "5", "--alpha", "1.2"],
        ["--ticker", "AAPL", "--benchmark-runs", "5", "--alpha", "nan"],
        ["--ticker", "AAPL", "--benchmark-mode", "multi-seed"],
        ["--ticker", "AAPL", "--alpha", "0.05"],
    ):
        err_buf = io.StringIO()
        code_bad = run(
            bad_args,
            stdout=io.StringIO(),
            stderr=err_buf,
            provider=provider,
            today_utc=date(2026, 12, 12),
        )
        assert code_bad != 0
        assert provider.calls == 1
        assert err_buf.getvalue().startswith("Error:")
        assert "Traceback" not in err_buf.getvalue()

    csv_in = _write_sample_csv(tmp_path / "bench_combo.csv")
    for combo_args in (
        ["--ticker", "AAPL", "--input", str(csv_in), "--benchmark-runs", "5"],
        ["--ticker", "AAPL", "--input", str(csv_in), "--benchmark-mode", "multi-seed"],
        ["--ticker", "AAPL", "--input", str(csv_in), "--alpha", "0.05"],
    ):
        err_combo = io.StringIO()
        code_combo = run(combo_args, stdout=io.StringIO(), stderr=err_combo, provider=provider)
        assert code_combo != 0
        assert provider.calls == 1
        assert err_combo.getvalue().startswith("Error:")
        assert "Traceback" not in err_combo.getvalue()

    # Insufficient history for requested fold count fails cleanly with Error:
    short_provider = _MockMarketProvider(rows=54)
    err_short = io.StringIO()
    code_short = run(
        ["--ticker", "AAPL", "--benchmark-runs", "10"],
        stdout=io.StringIO(),
        stderr=err_short,
        provider=short_provider,
        today_utc=date(2026, 12, 12),
    )
    assert code_short != 0
    assert err_short.getvalue().startswith("Error:")
    assert "Traceback" not in err_short.getvalue()
