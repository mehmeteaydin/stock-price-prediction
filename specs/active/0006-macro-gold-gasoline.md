# Spec 0006 — Macroeconomic Gold & Gasoline Price Proxies

- Status: In progress
- Mode: lite
- Plan: `specs/plans/0006-plan.md`
- Self-critique: done (all clarification questions resolved by human decision)

## Intent
Extend the `yfinance` daily macroeconomic proxy set with **Gold (`GC=F`)** and **RBOB Gasoline (`RB=F`)** commodity price series so users can evaluate how commodity inflation and energy-cost signals change Validation/Test forecast accuracy (`MAE`, `RMSE`, `MAPE`, `directional_accuracy`), next-day closing price forecasts (`T+1`), and model comparison charts across `NaiveBaseline`, `Ridge`, and `HistGradientBoostingRegressor`. All new commodity series must follow existing zero look-ahead alignment rules (forward-fill only, zero back-fill) and require zero new dependencies or API keys. Paid commodity APIs (FRED, EIA retail pump surveys) and automated feature-selection algorithms remain deliberately out of scope.

## Requirements
- **Gold & Gasoline macroeconomic ingestion (`BR-5`):** Fetch and normalize 3-year daily closing series from `yfinance` for `GC=F` (COMEX Gold Futures) and `RB=F` (NYMEX RBOB Gasoline Futures) alongside existing macroeconomic proxies (`^TNX`, `^VIX`, `^GSPC`, `DX-Y.NYB`) with strictly ascending unique UTC dates (`MacroSeries`).
- **Forward-only Gold & Gasoline feature engineering (`BR-5`):** Align `GC=F` and `RB=F` daily closes strictly forward-only by trading date (never back-filling) and compute daily level and 5-day percentage return features (`macro_gold_level`, `macro_gold_return_5d`, `macro_gasoline_level`, `macro_gasoline_return_5d`) inside the `macro` feature group.
- **Before/after impact comparison (`BR-6`, `BR-7`):** Make all 6 macroeconomic proxies (`^TNX`, `^VIX`, `^GSPC`, `DX-Y.NYB`, `GC=F`, `RB=F`) the default pipeline input so forecasts and charts reflect Gold and Gasoline out of the box, and expose an optional `--macro-proxies <symbols>` CLI flag (comma-separated subset) so users can compare the 4-macro baseline (`^TNX,^VIX,^GSPC,DX-Y.NYB`) against the 6-macro set directly on the same cached dataset.
- **Cache compatibility & fail-fast validation:** Automatically treat any legacy cached market-data bundle missing newly required macro symbols (such as pre-0006 4-macro cache files) as a cache miss and cleanly re-fetch all 6 required series; reject unknown, empty, duplicate, or malformed macro proxy inputs with typed `DataValidationError` and concise `stderr` output (no traceback).
- **Architectural isolation & domain alignment:** Keep `features/` pure (zero `yfinance`, network, or disk I/O imports; zero `.shift(-` or `.bfill(`) and update `docs/domain.md` (`BR-5`) to reflect the expanded 6-proxy macroeconomic set.

## User experience
none — no user interface (CLI-only tool; macro options, outputs, and error states are specified in Requirements and Acceptance criteria).

## Constraints & out of scope
- Sensitive area: None (`docs/domain.md`).
- **Supersedes `0002/AC-3` and `0003/AC-3` default macro proxy list:** Upgrades the default macroeconomic proxy list from 4 symbols (`^TNX`, `^VIX`, `^GSPC`, `DX-Y.NYB`) to 6 symbols (`^TNX`, `^VIX`, `^GSPC`, `DX-Y.NYB`, `GC=F`, `RB=F`); shipped specs under `specs/done/` remain immutable.
- Zero new third-party dependencies or external API keys required (uses existing `yfinance` / `pandas` / `numpy` stack).
- **Out of scope:** Paid commodity vendors, FRED / EIA retail pump price APIs, automated feature selection (Lasso/RFE), and cross-stock batch benchmarks.

## Acceptance criteria
- [ ] AC-1 — Daily `yfinance` ingestion fetches and validates `GC=F` (Gold) and `RB=F` (Gasoline) daily closing series (`MacroSeries`) alongside `^TNX`, `^VIX`, `^GSPC`, and `DX-Y.NYB` without reading `.info` or back-filling missing dates.
- [ ] AC-2 — Macroeconomic feature engineering aligns `GC=F` and `RB=F` series forward-only onto daily trading dates (`macro_gold_level`, `macro_gold_return_5d`, `macro_gasoline_level`, `macro_gasoline_return_5d`) and labels every new column under the `macro` feature group, while supporting explicit `macro_proxies` subset selection.
- [ ] AC-3 — Zero look-ahead perturbation proof: perturbing `GC=F` or `RB=F` observations at time `> t` produces bit-for-bit identical engineered macro feature values for every row at time `<= t`.
- [ ] AC-4 — Cache compatibility: reading a legacy cached bundle missing `GC=F` or `RB=F` triggers an automatic cache miss and cleanly re-fetches and caches a complete 6-proxy dataset.
- [ ] AC-5 — CLI runs include all 6 macro proxies by default (`BR-6`, `BR-7`), support direct before/after comparison via `--macro-proxies` (e.g., `^TNX,^VIX,^GSPC,DX-Y.NYB`), and reject invalid/empty/duplicate `--macro-proxies` before ingestion with typed `StockPredictionError`, concise `stderr` (`Error: ...`, zero traceback), and non-zero exit code.
- [ ] AC-6 — Determinism & documentation alignment: repeated runs on identical datasets produce identical macro features, Validation/Test metrics, next-day forecasts, and charts; `docs/domain.md` (`BR-5`) documents the expanded 6-proxy macro list (`^TNX`, `^VIX`, `^GSPC`, `DX-Y.NYB`, `GC=F`, `RB=F`).
- [ ] AC-7 — Architecture boundary checks confirm `features/` has zero forbidden imports or `.bfill(`.shift(-` calls; `./scripts/check --fast` and `./scripts/check` (including full-only 756-day offline integration verification with 6 macro proxies) pass offline with `Residue: clean (fast + full)`.

## Definition of Done
- [ ] Every acceptance criterion mapped to proof (test or reproducible observation)
- [ ] `scripts/check` green
- [ ] Independent review done; real findings fixed, noise rejected with written rationale, deferred ones in `specs/backlog.md`
- [ ] Docs / ADRs updated if behavior or architecture changed
- [ ] Spec moved to `specs/done/` (it becomes immutable there)

## Scorecard (fill at ship — honest numbers make the process improvable)
| Metric | Value |
|---|---|
| Spec revisions | 1 |
| Fix rounds | 1 |
| Review findings: real / noise / deferred | 2 / 0 / 0 |
| Regressions introduced | 0 |
| Bugs escaped to production | 0 |
