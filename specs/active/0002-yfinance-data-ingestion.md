# Spec 0002 — yfinance 3-Year Data Ingestion & Local Cache

- Status: Draft
- Mode: lite
- Plan: `specs/plans/0002-plan.md`
- Self-critique: pending (awaiting human approval of self-critique items)

## Intent
Allow users to run `stock-pred` for a single validated stock ticker without manually supplying a CSV file, automatically fetching and validating the last 3 years of split/dividend-adjusted daily OHLCV prices (`auto_adjust=True`), dated historical quarterly financial statements (income statement, balance sheet, cash flow), and daily macroeconomic proxy series (`^TNX`, `^VIX`, `^GSPC`, `DX-Y.NYB`) via `yfinance` with zero API keys. Support optional reproducible local caching so fetched market bundles can be reloaded offline without repeated remote calls, while preserving Spec 0001's explicit `--input <csv-path>` local CSV behavior unchanged. Technical, fundamental, and macroeconomic feature engineering (Spec 0003), `Ridge` and `HistGradientBoostingRegressor` modeling with walk-forward validation (Spec 0004), and PNG model comparison charts (Spec 0005) remain deliberately out of scope here.

## Requirements
- **Default 3-year market dataset ingestion:** Running `stock-pred --ticker <TICKER>` without `--input` fetches the ticker's 3-year split/dividend-adjusted daily OHLCV history, dated historical quarterly financial statements (never applying current-day snapshot fundamentals to historical dates), and daily macroeconomic proxy series (`^TNX`, `^VIX`, `^GSPC`, `DX-Y.NYB`), producing the deterministic `NaiveBaseline` forecast and summary/JSON output. Passing `--input <csv-path>` preserves Spec 0001's local CSV behavior (`>= 2` rows) without invoking the remote market-data provider.
  - [NEEDS CLARIFICATION: What minimum valid ascending trading-day count should 3-year yfinance ingestion require — >= 500 trading days (~2+ years, recommended, while requesting the full 3-year window and keeping --input CSV at >= 2 rows) or a stricter ~700-day minimum?]
- **Strict validation & zero look-ahead alignment:** Normalize daily trading dates to unique, strictly ascending UTC-normalized dates; validate required OHLCV fields and finite positive prices; never back-fill missing macro or fundamental values from future dates. Fail fast with concise `stderr` errors (never raw stack traces) and non-zero exit codes on invalid tickers, provider/network failures, or insufficient/corrupted primary data.
  - [NEEDS CLARIFICATION: When yfinance returns partial quarterly statements (free tier typically exposes 4-5 recent quarters) or a macro proxy fails, should primary OHLCV and all four macro proxies fail fast while quarterly fundamentals require at least 1 dated historical quarter across the three statements (recommended), or require all three quarterly statements to be non-empty?]
- **Optional reproducible local caching & path safety:** Support saving and reloading fetched market bundles from a validated local cache location (rejecting directory traversal `..`) so repeated runs for the same ticker can execute deterministically without network access, plus an explicit cache-refresh option.
  - [NEEDS CLARIFICATION: Should local caching be opt-in via --cache-dir <dir> + --refresh-cache (recommended — default runs leave zero disk side effects; cached bundles stay fresh for the same UTC calendar date unless refreshed) or enabled by default in a workspace-local .cache/ directory?]
- **Architectural boundary & offline verification contract:** Keep all `yfinance` network access and disk caching strictly inside the `data` module; `features`, `models`, `evaluation`, `reporting`, and `cli` remain free of `yfinance` imports and network I/O. Ensure all `scripts/check` tests run 100% offline using deterministic mocked/fixture provider responses (zero live Yahoo Finance calls in `scripts/check`).

## User experience
none — no user interface (CLI-only tool; command invocation, options, summary/JSON outputs, and error states are defined in Requirements and Acceptance criteria).

## Constraints & out of scope
- Sensitive area: None (`docs/domain.md`).
- Zero API keys (`yfinance` public endpoints only); new third-party dependencies (`yfinance`, `pandas`, `numpy`) must be pinned in `uv.lock` and reviewed per `docs/security.md`.
- **Out of scope (deferred to subsequent specs):**
  - Technical, fundamental, and macroeconomic feature engineering pipelines (Spec 0003).
  - `Ridge` and `HistGradientBoostingRegressor` training and walk-forward evaluation metrics (Spec 0004).
  - Headless PNG model comparison charts (Spec 0005).
  - External paid data vendors or FRED API integration, multi-ticker portfolios, and web UI/API servers.

## Acceptance criteria
- [ ] AC-1 — Invoking `stock-pred --ticker <TICKER>` without `--input` fetches the 3-year adjusted daily OHLCV, dated quarterly financials, and daily macro proxies (`^TNX`, `^VIX`, `^GSPC`, `DX-Y.NYB`) through the `data` boundary, outputs the deterministic `NaiveBaseline` summary (and optional JSON), and exits `0`.
- [ ] AC-2 — Passing `--input <csv-path>` preserves Spec 0001 offline CSV behavior (`>= 2` ascending rows) without invoking the remote market-data provider.
- [ ] AC-3 — Multi-level or raw column responses from `yfinance` are normalized to canonical ascending unique UTC daily trading dates with `auto_adjust=True`; empty responses, malformed/non-positive closes, duplicate/non-ascending dates, or primary histories below the 3-year minimum threshold fail fast with a concise `stderr` error (no stack trace) and non-zero exit code.
- [ ] AC-4 — Historical quarterly financial ingestion uses dated quarterly statements only (never current-day snapshot `ticker.info` broadcast onto historical rows), and macro proxy alignment never back-fills from future dates.
- [ ] AC-5 — Remote fetch failures (provider exception, empty primary series, or failed required macro proxy) fail fast with a concise `stderr` error (no stack trace) and non-zero exit code.
- [ ] AC-6 — Specifying a valid cache directory writes the fetched market bundle on cache miss and reloads it identically on cache hit without calling the remote provider; passing the cache-refresh option bypasses the cached bundle and re-fetches.
- [ ] AC-7 — Providing a cache directory path containing directory traversal (`..`) fails before creating or reading any cache file, prints a concise `stderr` error (no stack trace), and exits non-zero.
- [ ] AC-8 — Architecture boundary tests confirm only `data` may import `yfinance`, and both `./scripts/check --fast` and `./scripts/check` (full, including offline end-to-end mocked ingestion + caching integration test) pass 100% offline with `Residue: clean (fast + full)`.

## Definition of Done
- [ ] Every acceptance criterion mapped to proof (test or reproducible observation)
- [ ] `scripts/check` green
- [ ] Independent review done; real findings fixed, noise rejected with written rationale, deferred ones in `specs/backlog.md`
- [ ] Docs / ADRs updated if behavior or architecture changed
- [ ] Spec moved to `specs/done/` (it becomes immutable there)

## Scorecard (fill at ship — honest numbers make the process improvable)
| Metric | Value |
|---|---|
| Spec revisions | |
| Fix rounds | |
| Review findings: real / noise / deferred | |
| Regressions introduced | |
| Bugs escaped to production | |
