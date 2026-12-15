# Domain

## Ubiquitous language

| Term | Meaning | Notes / not to be confused with |
|---|---|---|
| Ticker | Validated exchange symbol for a single publicly traded company (e.g., `AAPL`, `MSFT`) | Not a multi-ticker portfolio or basket |
| Trading Day | A calendar date on which the target exchange was open and produced a valid daily bar | Normalized to timezone-naive UTC date; excludes weekends/holidays |
| Adjusted Close | Daily closing price adjusted for stock splits and dividends via `yfinance` `auto_adjust=True` | Never use unadjusted `Close` across split events |
| Look-ahead Leakage | Any feature, scaler, or imputation step using information from time `> t` when predicting `t+1` | Forbidden across all features, splits, and preprocessing |
| Reporting Lag | Conservative delay applied after a fiscal quarter's period-end date before fundamental figures become available | Prevents using earnings before public release |
| Naive Baseline | Benchmark predictor stating next trading day's close equals today's close (`ŷ_{t+1} = y_t`) | Mandatory baseline in every evaluation and comparison chart |
| Technical Indicators | Features computed purely from historical daily OHLCV (lags, moving averages, RSI, MACD, Bollinger bands, volatility, volume ratios) | Distinct from fundamental and macro groups |
| Fundamental Indicators | Historical financial ratios/metrics derived from dated quarterly statements (`quarterly_income_stmt`, `quarterly_balance_sheet`, `quarterly_cashflow`) | Never populated from current-day `ticker.info` snapshot |
| Macroeconomic Indicators | Daily market-level macro proxies fetched via `yfinance` (`^TNX`, `^VIX`, `^GSPC`, `DX-Y.NYB`, `GC=F`, `RB=F`) | Forward-filled by trading date only; never back-filled |
| Walk-forward Validation | Expanding or rolling chronological evaluation across multiple out-of-sample folds | Never randomized k-fold cross-validation |

## Business rules
- **BR-1:** Each pipeline run predicts the next trading day's closing price (`t+1 Close`) for a single validated stock ticker.
- **BR-2:** Historical price input covers the last 3 years of daily trading data (`auto_adjust=True`) with strictly ascending, unique trading dates; empty responses or insufficient history fail fast with `InsufficientHistoryError`.
- **BR-3:** All train, validation, and test splits are strictly chronological — rows are never shuffled.
- **BR-4:** Preprocessing transformers and scalers are fit exclusively on training windows and applied to subsequent validation/test rows.
- **BR-5:** Features are partitioned into three explicit groups — `technical`, `fundamental`, and `macro` — with zero look-ahead leakage: quarterly fundamentals are aligned with a conservative reporting-lag buffer and forward-filled only (current-day `ticker.info` is never applied to historical rows); macro proxies (`^TNX`, `^VIX`, `^GSPC`, `DX-Y.NYB`, `GC=F`, `RB=F`) are aligned by trading date with forward-fill only (no back-fill).
- **BR-6:** Every model evaluation reports MAE, RMSE, MAPE, and directional accuracy side by side with `NaiveBaseline`.
- **BR-7:** Visual reporting includes model comparison charts showing actual vs. predicted price trajectories across models and metric comparison bars benchmarked against `NaiveBaseline`.
- **BR-8:** Outputs are informational and research-only; no financial advice, brokerage connectivity, or order execution exists.

## Key domain invariants
- **Zero temporal leakage:** Perturbing any market, fundamental, or macro row at time `> t` must never alter computed feature values at time `<= t` or scaler parameters fit on training windows `<= t`.
- **Deterministic reproducibility:** Given identical input data and `random_state`, feature engineering, model training, evaluation metrics, and rendered outputs are reproducible.
- **Fail-fast data integrity:** Missing, non-monotonic, or corrupted primary OHLCV series raise explicit typed errors rather than silently imputing from future rows.

## Sensitive areas
None — the system processes public `yfinance` market data only, with no real-money execution, user accounts, personal data (PII), or paid credentials.
