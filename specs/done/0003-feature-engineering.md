# Spec 0003 — Technical, Fundamental, and Macroeconomic Feature Engineering

- Status: Shipped
- Mode: lite
- Plan: `specs/plans/0003-plan.md`
- Self-critique: done

## Intent
Transform a validated 3-year single-stock market dataset (adjusted daily OHLCV, dated historical quarterly financial statements, and daily macroeconomic proxy series) into a deterministic, leak-free modeling table organized into three explicit feature families: Technical Indicators, Fundamental Indicators, and Macroeconomic Indicators. Pair each eligible historical trading day `t` with its aligned next-trading-day closing price target (`t+1 Close`) for supervised training and evaluation while preserving the latest trading day `T` as a dedicated inference feature row (without a target) so downstream models can forecast tomorrow's closing price. Enforce strict temporal anti-leakage across every rolling calculation, reporting-lagged fundamental alignment, and forward-only macro alignment; model fitting/scaling (`Ridge`, `HistGradientBoostingRegressor`), walk-forward backtesting (Spec 0004), and PNG model comparison charts (Spec 0005) remain deliberately out of scope.

## Requirements
- **Three explicit feature families (`BR-5`):** Build deterministic, strictly backward-looking features partitioned with explicit group metadata (`technical`, `fundamental`, `macro`):
  - *Technical Indicators:* Lagged closes (`1`, `5`, `10` days), simple moving averages (`5`, `20`, `50` days), short-horizon returns (`1`, `5` days), rolling return volatility (`10`, `20` days), RSI (`14` days), MACD (`12`/`26` EMA spread and `9`-day signal), Bollinger band relative position (`20` days), and relative volume ratio (`20` days).
  - *Fundamental Indicators:* Historical financial metrics and ratios derived solely from dated quarterly statements (revenue, net income, net margin, operating cash flow, total assets, and quarter-over-quarter revenue growth when at least 2 quarters exist), aligned strictly after a conservative configurable reporting lag (default `45` calendar days after each quarter's `period_end`) and carried forward only (never using snapshot fundamentals or back-filling from future quarters). On historical trading days prior to the earliest reporting-lagged quarterly statement, fundamental metric columns emit missing values (`NaN`) alongside an explicit availability indicator (`fund_available`: `0.0` / `1.0`) to preserve full 3-year OHLCV history with zero look-ahead leakage.
  - *Macroeconomic Indicators:* Forward-filled (never back-filled) daily levels and 5-day changes/returns for the four macroeconomic proxies (`^TNX`, `^VIX`, `^GSPC`, `DX-Y.NYB`).
- **Separated target alignment & latest inference row:** Feature builders never access rows `> t`. A dedicated target-assembly step aligns day `t`'s feature row with day `t+1`'s observed closing price for training/evaluation rows and exposes day `T`'s feature row separately (with no target) for next-day inference. Drop only initial technical warm-up rows where rolling windows are incomplete, failing fast if insufficient post-warmup supervised rows remain.
- **Selectable feature families & library surface:** Deliver the feature engineering pipeline as a pure library API inside `features/` supporting explicit selection of any non-empty subset of (`technical`, `fundamental`, `macro`) for downstream ablation and model experiments; `stock-pred` CLI remains unchanged until Spec 0004 integrates ML models.
- **Strict architectural isolation & determinism:** Keep all feature computation strictly inside the `features` module with zero `yfinance`, network, or disk I/O imports and zero forbidden sibling imports (`data`, `models`, `evaluation`, `reporting`, `cli`). Given identical input datasets, outputs are bit-for-bit deterministic.

## User experience
none — no user interface (pure domain feature engineering pipeline consumed by downstream modeling and CLI workflows).

## Constraints & out of scope
- Sensitive area: None (`docs/domain.md`).
- Zero look-ahead leakage invariant (`docs/domain.md`): perturbing any OHLCV, fundamental, or macro observation at time `> t` must never alter any engineered feature value at time `<= t`.
- Zero new third-party dependencies required (uses existing locked Python 3.13 / `numpy` / `pandas` / standard library stack).
- **Out of scope (deferred to subsequent specs):**
  - Training/fitting scalers or imputers (must happen strictly inside chronological training folds in Spec 0004).
  - `Ridge` and `HistGradientBoostingRegressor` models, walk-forward validation, and error metric tables (Spec 0004).
  - Headless PNG model comparison charts (Spec 0005).
  - External FRED macro series or live `yfinance` calls inside `features/`.

## Acceptance criteria
- [x] AC-1 — Technical indicator builder computes all specified backward-looking OHLCV indicators (lags, SMAs, returns, rolling volatility, RSI-14, MACD/signal, Bollinger position, volume ratio) with finite `float64` values after the warm-up window and labels every column under the `technical` feature group.
- [x] AC-2 — Fundamental indicator builder computes dated quarterly metrics/ratios strictly after the configured reporting lag, carries values forward only (never back-filling from future quarters), labels every column under the `fundamental` feature group, and handles partial statements deterministically.
- [x] AC-3 — Macroeconomic indicator builder aligns `^TNX`, `^VIX`, `^GSPC`, and `DX-Y.NYB` forward-only (never back-filling), computes daily levels and 5-day changes/returns, and labels every column under the `macro` feature group.
- [x] AC-4 — Anti-leakage perturbation proof: perturbing any primary OHLCV bar, quarterly statement, or macro observation at time `> t` produces bit-for-bit identical engineered feature values for every row at time `<= t`.
- [x] AC-5 — Dedicated target assembly pairs every post-warmup training/evaluation row `t` with exact `Close[t+1]`, excludes the final day `T` from supervised targets while returning `T`'s feature row separately for next-day inference, and preserves strictly ascending trading dates.
- [x] AC-6 — Invalid or insufficient inputs (empty dataset, too few rows to clear the technical warm-up window, or unknown feature-group names) fail fast with typed `StockPredictionError` (`DataValidationError` / `InsufficientHistoryError`).
- [x] AC-7 — Identical input datasets produce identical feature names, group metadata, feature matrices, target vectors, and inference feature rows across repeated runs.
- [x] AC-8 — Architecture boundary tests confirm `features/` has zero network/disk I/O, zero `yfinance` / `data` / `models` / `evaluation` / `reporting` / `cli` imports, and zero `.shift(-` or `.bfill(` inside feature builders; `./scripts/check --fast` and `./scripts/check` (including a full-only 756-day synthetic feature-pipeline integration test) pass offline with zero regressions.

## Definition of Done
- [x] Every acceptance criterion mapped to proof (test or reproducible observation)
- [x] `scripts/check` green
- [x] Independent review done; real findings fixed, noise rejected with written rationale, deferred ones in `specs/backlog.md`
- [x] Docs / ADRs updated if behavior or architecture changed
- [x] Spec moved to `specs/done/` (it becomes immutable there)

## Scorecard (fill at ship — honest numbers make the process improvable)
| Metric | Value |
|---|---|
| Spec revisions | 0 |
| Fix rounds | 1 |
| Review findings: real / noise / deferred | 1 / 0 / 0 |
| Regressions introduced | 0 |
| Bugs escaped to production | 0 |
