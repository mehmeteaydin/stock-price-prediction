"""Full-only offline end-to-end integration test for the walking skeleton."""

import json
import random
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

from stock_price_prediction.reporting import DISCLAIMER


def _generate_three_year_csv(csv_path: Path, *, trading_days: int = 756, seed: int = 42) -> float:
    rng = random.Random(seed)
    current_date = date(2023, 1, 2)
    price = 150.0
    lines = ["Date,Close"]
    count = 0
    while count < trading_days:
        if current_date.weekday() < 5:
            price = max(1.0, round(price + rng.uniform(-2.0, 2.1), 2))
            lines.append(f"{current_date.isoformat()},{price:.2f}")
            count += 1
        current_date += timedelta(days=1)
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return price


@pytest.mark.slow
def test_end_to_end_three_year_synthetic_cli(tmp_path: Path) -> None:
    """AC-8: Run stock-pred twice on a 756-day synthetic CSV and verify deterministic output."""
    csv_path = tmp_path / "aapl_3y.csv"
    expected_last_close = _generate_three_year_csv(csv_path, trading_days=756, seed=42)
    out_a = tmp_path / "forecast_a.json"
    out_b = tmp_path / "forecast_b.json"
    stock_pred = Path(sys.executable).parent / "stock-pred"

    proc_a = subprocess.run(
        [
            str(stock_pred),
            "--ticker",
            "AAPL",
            "--input",
            str(csv_path),
            "--output-json",
            str(out_a),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    proc_b = subprocess.run(
        [
            str(stock_pred),
            "--ticker",
            "AAPL",
            "--input",
            str(csv_path),
            "--output-json",
            str(out_b),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc_a.returncode == 0
    assert proc_b.returncode == 0
    assert proc_a.stderr == ""
    assert proc_b.stderr == ""
    assert "Ticker: AAPL" in proc_a.stdout
    assert f"Last close: {expected_last_close:.2f}" in proc_a.stdout
    assert f"Predicted next close: {expected_last_close:.2f}" in proc_a.stdout
    assert "Model: NaiveBaseline" in proc_a.stdout
    assert DISCLAIMER in proc_a.stdout

    raw_a = out_a.read_text(encoding="utf-8")
    raw_b = out_b.read_text(encoding="utf-8")
    assert raw_a == raw_b
    payload = json.loads(raw_a)
    assert payload["ticker"] == "AAPL"
    assert payload["model_name"] == "NaiveBaseline"
    assert payload["last_close"] == pytest.approx(expected_last_close)
    assert payload["predicted_close"] == pytest.approx(expected_last_close)
    assert payload["notice"] == DISCLAIMER
