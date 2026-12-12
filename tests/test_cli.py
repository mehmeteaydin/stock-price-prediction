"""CLI tests covering AC-1 through AC-5."""

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from stock_price_prediction.cli.main import run
from stock_price_prediction.reporting import DISCLAIMER


def _write_sample_csv(path: Path) -> Path:
    path.write_text(
        "Date,Close\n2025-01-02,150.10\n2025-01-03,152.40\n",
        encoding="utf-8",
    )
    return path


def test_valid_ticker_produces_naive_forecast(tmp_path: Path) -> None:
    """AC-1: Valid ticker + ascending CSV prints summary with NaiveBaseline forecast and exits 0."""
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


def test_malformed_ticker_cli_error(tmp_path: Path) -> None:
    """AC-2: Malformed ticker exits non-zero with concise stderr message and no traceback."""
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
    """AC-3: Insufficient or invalid CSV exits non-zero with concise stderr message."""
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


def test_missing_input_arg_fails() -> None:
    """AC-3: Omitting required --input fails cleanly via CLI without silent synthetic fallback."""
    stock_pred = Path(sys.executable).parent / "stock-pred"
    proc = subprocess.run(
        [str(stock_pred), "--ticker", "AAPL"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "--input" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_cli_writes_deterministic_json(tmp_path: Path) -> None:
    """AC-4: Identical CLI inputs produce byte-identical JSON output files."""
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
    """AC-5: Directory traversal ('..') in --output-json fails before writing any file."""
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
