# stock-price-prediction

Single-stock next-day closing price forecasting CLI (`stock-pred`) built on 3-year daily
`yfinance` data, leak-free feature engineering across three indicator families, classical ML
models, repeated statistical hypothesis testing, and headless comparison charts.

> **Educational research only.** Outputs are generated for machine learning experimentation and
> statistical analysis — not financial or investment advice.

## Highlights

- **Single-stock, 3-year daily pipeline** via `yfinance` with optional local CSV baseline
  (`--input`) and daily disk caching (`--cache-dir`, `--refresh-cache`).
- **Strict zero-leakage design:** chronological splits (no shuffling), conservative reporting lag
  (`45` days) on quarterly fundamentals, forward-fill-only macro alignment, no `ticker.info`
  leakage, and training-window-only fitting for feature filtering, imputation, and scaling.
- **34 engineered features** across three families:
  - **Technical (15):** lagged closes, SMAs (5/20/50), 1d/5d returns, rolling volatility (10/20),
    RSI-14, MACD & signal, Bollinger Band position, and volume ratio.
  - **Fundamental (7):** statement availability flag, revenue, net income, net margin, operating
    cash flow, total assets, and QoQ revenue growth.
  - **Macroeconomic (12):** level + 5-day change/return for `^TNX` (10Y Treasury), `^VIX`,
    `^GSPC` (S&P 500), `DX-Y.NYB` (USD Index), `GC=F` (Gold), and `RB=F` (Gasoline).
- **Training-only feature elimination:** drops near-constant (`variance <= 1e-12`) and highly
  collinear (`|r| > 0.95`) features strictly on each training window.
- **5 model families:** `NaiveBaseline`, `Ridge` (L2 linear, closed-form),
  `HistGradientBoostingRegressor`, `RandomForestRegressor`, and `MLP` (with train-only feature
  and target `StandardScaler`).
- **Repeated statistical benchmarking (`--benchmark-runs N`):** evaluates models over repeated
  expanding `walk-forward` folds (default) or `multi-seed` splits (`N >= 5`, e.g. `30`), running:
  - Descriptive error metrics with 95% confidence intervals (MAE, RMSE, directional accuracy)
  - Shapiro-Wilk normality check
  - Friedman omnibus test
  - Holm-Bonferroni corrected Wilcoxon signed-rank pairwise tests
  - Diebold-Mariano HAC forecast-error test
  - Binomial directional accuracy test (`H0: p = 0.50`)
- **Reporting & charts:** deterministic JSON/CSV reports and headless Matplotlib (`Agg`) PNG
  charts (actual vs. predicted, error comparison, retained features, benchmark distributions, and
  hypothesis-test matrix).

## Requirements

- Python `>=3.13,<3.14`
- [`uv`](https://docs.astral.sh/uv/) for dependency management

## Installation

```bash
uv sync
```

## Quickstart

### 1. Standard multi-model run (70/15/15 chronological split)

```bash
uv run stock-pred \
  --ticker AAPL \
  --cache-dir outputs/cache \
  --output-json outputs/aapl_forecast.json \
  --output-csv outputs/aapl_test_preds.csv \
  --charts-dir outputs/charts
```

### 2. Repeated statistical benchmark (30-fold expanding walk-forward)

```bash
uv run stock-pred \
  --ticker AAPL \
  --cache-dir outputs/cache \
  --benchmark-runs 30 \
  --benchmark-mode walk-forward \
  --alpha 0.05 \
  --output-json outputs/benchmark_wf/aapl_benchmark.json \
  --output-csv outputs/benchmark_wf/aapl_benchmark.csv \
  --charts-dir outputs/benchmark_wf
```

### 3. Feature group & macro ablation

```bash
# Technical indicators only
uv run stock-pred --ticker AAPL --feature-groups technical

# Disable training-window variance/correlation filter
uv run stock-pred --ticker AAPL --no-feature-filter

# Custom macro proxy subset
uv run stock-pred --ticker AAPL --macro-proxies "^TNX,^VIX,^GSPC,DX-Y.NYB"
```

### 4. Offline CSV baseline (`NaiveBaseline`)

```bash
uv run stock-pred --ticker AAPL --input path/to/daily_close.csv
```

## CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--ticker` | *(required)* | Single stock ticker symbol (e.g. `AAPL`, `NVDA`, `KO`). |
| `--input` | `None` | Local historical daily CSV (`Date`, `Close`) for offline `NaiveBaseline` run. |
| `--cache-dir` | `None` | Directory for reproducible daily market-data bundle caching. |
| `--refresh-cache` | `false` | Bypass cached bundle and re-fetch from the provider. |
| `--feature-groups` | `technical,fundamental,macro` | Comma-separated subset of feature groups. |
| `--macro-proxies` | `^TNX,^VIX,^GSPC,DX-Y.NYB,GC=F,RB=F` | Comma-separated subset of supported macro proxies. |
| `--no-feature-filter` | `false` | Disable training-window variance and correlation elimination. |
| `--min-variance` | `1e-12` | Minimum training-window variance to retain a feature. |
| `--max-correlation` | `0.95` | Maximum training-window `|Pearson r|` between retained feature pairs. |
| `--benchmark-runs` | `None` | Enable repeated statistical benchmark (`N >= 5`, e.g. `20` or `30`). |
| `--benchmark-mode` | `walk-forward` | Benchmark protocol: `walk-forward` or `multi-seed`. |
| `--alpha` | `0.05` | Significance level for hypothesis tests. |
| `--output-json` | `None` | Path for JSON forecast/benchmark report. |
| `--output-csv` | `None` | Path for CSV predictions/benchmark report. |
| `--charts-dir` | `None` | Directory for headless PNG charts. |

## Models

| Model | Class / Identifier | Scaling | Notes |
|---|---|---|---|
| Naive persistence | `NaiveBaseline` | None | Predicts `ŷ(t+1) = y(t)`. |
| Ridge regression | `Ridge` | Train-only `StandardScaler` (features) | L2-regularized closed-form linear model; deterministic. |
| Gradient boosting | `HistGradientBoostingRegressor` | None | Nonlinear tree ensemble; bounded by training target range. |
| Random forest | `RandomForestRegressor` | None | Bagged tree ensemble; bounded by training target range. |
| Neural network | `MLP` | Train-only `StandardScaler` (features + target) | Backpropagation with Adam; sensitive to seeds and collinearity. |

## Project Structure

```text
src/stock_price_prediction/
├── cli/          # argparse CLI entrypoint (stock-pred)
├── data/         # yfinance provider, CSV loader, cache, and frame normalizers
├── features/     # technical (15), fundamental (7), macro (12) builders + pipeline
├── models/       # NaiveBaseline, Ridge, HistGBR, RandomForest, MLP
├── evaluation/   # chronological split, feature filter, runner, stats, benchmark
├── reporting/    # summary formatters, JSON/CSV writers, headless PNG charts
├── errors.py     # domain exception hierarchy
└── types.py      # immutable dataclasses and shared types
tests/            # unit, integration, and slow end-to-end tests
docs/             # architecture, domain, conventions, testing, security, git, ADRs
specs/            # shipped specs (done/), plans/, and backlog
scripts/          # check, doctor, gate, status, and workspace utilities
```

## Development & Verification

This repository uses a single verification contract (`scripts/check`), configured in
`scripts/check.conf` (`ruff check`, `ruff format --check`, `mypy --strict`, and `pytest`):

```bash
./scripts/check --fast    # lint, format, mypy, and non-slow unit tests
./scripts/check           # full verification including slow tests
./scripts/doctor --strict # workspace, spec, and gate health check
```

## Engineering Workflow

Process governance follows the workspace rules in [AGENTS.md](AGENTS.md) and the references in
`docs/`, `specs/`, and `workflows/` (spec → plan → build → independent review → verify → ship).
All project documentation is maintained in English; protocol fields remain English.
