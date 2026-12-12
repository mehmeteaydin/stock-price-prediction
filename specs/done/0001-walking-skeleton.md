# Spec 0001 — Walking Skeleton

- Status: Shipped
- Mode: lite
- Plan: `specs/plans/0001-plan.md`
- Self-critique: done

## Intent
Deliver the smallest runnable, end-to-end verified slice of `stock-price-prediction` so a user can invoke the CLI for a single validated stock ticker against historical daily closing-price data, obtain a deterministic next-trading-day closing price forecast from `NaiveBaseline` (`ŷ_{t+1} = y_t`), and receive both a concise terminal summary and an optional structured JSON output. This slice establishes the six-module architecture boundaries (`data`, `features`, `models`, `evaluation`, `reporting`, `cli`) and activates the project's automated offline verification contract for all subsequent feature specs. Live `yfinance` market downloads, technical/fundamental/macro feature engineering, `Ridge` and `HistGradientBoostingRegressor` training, walk-forward backtesting, and PNG model comparison charts are deliberately excluded here and deferred to subsequent specs.

## Requirements
- **Single-ticker forecast execution:** Accepting a validated ticker symbol and a required local historical daily closing-price CSV input (`--input <csv-path>`; fail fast if omitted, no silent synthetic fallback) via the `stock-pred` CLI produces a deterministic next-trading-day closing price forecast using `NaiveBaseline` (`predicted_close = last_close`) and exits `0`.
- **Boundary input validation:** Reject malformed tickers (outside `^[A-Z0-9.\-^=]{1,12}$`), omitted/empty/unreadable historical inputs, missing required date/close values, duplicate or non-ascending trading dates, and histories shorter than the Spec 0001 minimum threshold (`>= 2` valid ascending trading days; the full 3-year threshold is enforced in Spec 0002) with a clear actionable error message on `stderr` (never raw stack traces) and a non-zero exit code.
- **Deterministic reporting & safe output paths:** Print a concise summary to `stdout` containing the ticker, last trading date, last closing price (2 decimals), predicted next-day closing price (2 decimals), model name (`NaiveBaseline`), and a non-advisory disclaimer (`BR-8`). When an optional structured JSON output path is provided, validate it against directory traversal (`..`) and write the deterministic forecast record.
- **Architectural boundary enforcement:** Organize the system into the six defined modules (`data`, `features`, `models`, `evaluation`, `reporting`, `cli`) and automatically fail verification if forbidden cross-module or external-network dependencies are introduced.
- **Active automated verification:** Provide working fast and full offline verification profiles with deterministic synthetic fixtures and zero leftover background processes.

## User experience
none — no user interface (CLI-only tool; command invocation, summary output, optional JSON output, and error states are specified in Requirements and Acceptance criteria).

## Constraints & out of scope
- Sensitive area: None (`docs/domain.md`).
- **Walking skeleton scope:** This spec establishes the Python 3.13 / `uv` project toolchain, the 6-module package layout under `src/stock_price_prediction/`, and activates the planned steps in `scripts/check.conf` (fast + full profiles verified with `./scripts/residue`).
- **Out of scope (deferred to subsequent specs):**
  - Live `yfinance` OHLCV, quarterly financial, and macro proxy downloading & caching (Spec 0002).
  - Technical, fundamental, and macroeconomic feature engineering pipelines (Spec 0003).
  - `Ridge` and `HistGradientBoostingRegressor` models and walk-forward evaluation metrics (Spec 0004).
  - Headless PNG model comparison charts (actual vs. predicted curves and metric bar charts) (Spec 0005).
  - Any web UI, REST API, multi-ticker portfolio optimization, or brokerage/trade execution.

## Acceptance criteria
- [x] AC-1 — Valid ticker and valid ascending daily close history produce a deterministic `NaiveBaseline` forecast (`predicted_close == last_close`), print ticker, last trading date, last close (2 decimals), predicted close (2 decimals), model name, and non-advisory notice to `stdout`, and exit `0`.
- [x] AC-2 — Malformed ticker symbols (empty, whitespace, >12 characters, or containing path/shell characters such as `../AAPL`) fail with a non-zero exit code and a concise actionable error on `stderr` with no raw stack trace.
- [x] AC-3 — Empty input, missing required columns/values, non-ascending or duplicate trading dates, or fewer rows than the minimum valid trading-day threshold fail with a non-zero exit code and a concise actionable error on `stderr` with no raw stack trace.
- [x] AC-4 — Providing a valid JSON output path writes deterministic JSON containing ticker, last trading date, last close, predicted close, model name, and non-advisory notice; identical inputs produce identical JSON output.
- [x] AC-5 — Providing an output path containing directory traversal (`..`) fails before writing any file, exits non-zero, and prints a concise actionable error on `stderr` with no raw stack trace.
- [x] AC-6 — Automated architecture boundary tests enforce `docs/architecture.md` forbidden dependencies (verifying `features`, `models`, `evaluation`, and `reporting` never import `yfinance` or forbidden sibling modules, and `cli` performs orchestration only).
- [x] AC-7 — `./scripts/check --fast` runs real lint, format, type-check, and fast unit/boundary tests offline (non-zero test count) and exits `0` with `CHECK GREEN (fast, …)`.
- [x] AC-8 — `./scripts/check` (full profile) runs all fast steps plus at least one full-only offline end-to-end synthetic 3-year (~756 trading days) CLI integration test (non-zero test count), exits `0` with `CHECK GREEN (full, …)`, and passes `./scripts/residue` + `./scripts/residue --fast` cleanly (`Residue: clean (fast + full)`).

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
| Fix rounds | 0 |
| Review findings: real / noise / deferred | 0 / 0 / 0 |
| Regressions introduced | 0 |
| Bugs escaped to production | 0 |
