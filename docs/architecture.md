# Architecture

## System overview
`stock-price-prediction` is a Python 3.13 CLI and ML forecasting pipeline structured as a 6-module modular monolith under `src/stock_price_prediction/`. It predicts the next trading day's closing price for a single stock using the last 3 years of daily `yfinance` market data, three explicit feature families (technical, fundamental, macroeconomic), classical ML models benchmarked against a naive baseline, and headless model comparison charts. The modular monolith style avoids unnecessary service overhead for a single-process CLI while preserving strict offline testability and clean boundaries if an API or UI is added later.

## Modules / components and ownership

| Module | Single responsibility | Owns |
|---|---|---|
| `data` | Fetch, validate, normalize, and optionally cache 3-year daily OHLCV (`auto_adjust=True`), historical quarterly financials, and daily macro proxy series from `yfinance` | Raw/normalized market DataFrames, input schemas, local cache artifacts |
| `features` | Pure, leak-free feature engineering partitioned into `technical`, `fundamental`, and `macro` subcomponents, plus explicit `t+1 Close` target alignment | Feature matrices, feature group metadata, target alignment logic |
| `models` | Uniform fit/predict wrappers for `NaiveBaseline`, `Ridge`, `HistGradientBoostingRegressor`, `RandomForest`, and `MLP` | Estimator configurations, deterministic random seeds, trained model wrappers |
| `evaluation` | Chronological and walk-forward time-series splitting, repeated statistical benchmarking, error metrics (MAE, RMSE, MAPE, directional accuracy), and hypothesis testing (Shapiro-Wilk, Friedman, paired Wilcoxon/Holm-Bonferroni, Diebold-Mariano HAC, Binomial) benchmarked against `NaiveBaseline` | Split schedules, evaluation/benchmark summaries, statistical test DTOs |
| `reporting` | Terminal summary formatting, structured JSON/CSV output, and headless (`Agg`) `matplotlib` PNG charts including multi-model comparison plots (actual vs. predicted curves, metric bars, retained features) and benchmark statistical plots (MAE/RMSE distributions and hypothesis p-value matrix) | Rendered reports and chart image outputs |
| `cli` | Command-line argument parsing, boundary input validation, pipeline orchestration, typed error handling, and process exit codes | CLI interface and end-to-end execution wiring |

## Communication rules
- `cli` orchestrates the pipeline via direct synchronous calls along the acyclic DAG: `cli` -> (`data`, `features`, `models`, `evaluation`, `reporting`).
- Modules exchange typed DataFrames and immutable result DTOs; no global mutable state is shared across modules.
- Preprocessing and scaling (`StandardScaler`, etc.) are owned by model pipelines or `evaluation` fold boundaries and are fit strictly on training windows.

## Forbidden dependencies (make them testable)
1. `features`, `models`, and `evaluation` never import `yfinance` or perform network or disk I/O.
2. `features` never imports `models`, `evaluation`, `reporting`, or `cli`.
3. Feature builders (`technical`, `fundamental`, `macro`) never access future rows (`shift(-k)` and `bfill` are forbidden in feature columns; only the dedicated target builder shifts `Close` by `-1`; `ticker.info` is forbidden on historical rows).
4. `models` never imports `data`, `reporting`, or `cli`.
5. `reporting` never imports `yfinance` or fits/trains models.
6. `cli` never implements feature math, time-series splitting, or model training inline.

## Deliberately out of scope
- Live or paper trade execution and brokerage API integrations.
- Multi-ticker portfolio optimization or cross-sectional universe ranking.
- Web UI, REST API server, or interactive notebook-driven production workflows.
- Deep learning sequence models (LSTM, GRU, transformers) in v1.
- Paid market data vendors or external macro APIs (e.g., FRED) — v1 uses `yfinance` exclusively with zero API keys.
