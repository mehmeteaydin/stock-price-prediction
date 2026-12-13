# Spec 0004 — Ridge & HistGradientBoostingRegressor Models, 70/15/15 Evaluation, and CLI Integration

- Status: In progress
- Mode: lite
- Plan: `specs/plans/0004-plan.md`
- Self-critique: done (all clarification questions resolved by human decision)

## Intent
Deliver classical ML next-day closing price forecasting (`Ridge` and `HistGradientBoostingRegressor`) alongside the mandatory `NaiveBaseline` persistence benchmark, evaluated through a strictly chronological `70/15/15` Train/Validation/Test split (`MAE`, `RMSE`, `MAPE`, and directional accuracy per `BR-3`, `BR-4`, `BR-6`). Integrate multi-model training, evaluation, and next-day forecasting into the `stock-pred` CLI with deterministic terminal comparison summaries and structured JSON/CSV outputs while preserving Spec 0001's lightweight `--input <csv-path>` override (`NaiveBaseline`). Persist out-of-sample Test actual versus predicted trajectories in evaluation results for downstream visualization; headless PNG model comparison charts (Spec 0005) remain deliberately out of scope here.

## Requirements
- **Multi-model next-day forecasting (`BR-1`, `BR-4`, `BR-6`):** Support `NaiveBaseline` (`ŷ_{t+1} = y_t`), `Ridge` (linear regression with missing-value imputation and feature scaling fit strictly inside the active training split, never on Validation or Test rows), and `HistGradientBoostingRegressor` with explicit deterministic `random_state` (default `42`). Produce next-day closing price forecasts for all three models from the latest inference feature row after fitting on 100% of supervised rows (`BR-1`).
- **Chronological `70/15/15` Train / Validation / Test evaluation (`BR-3`, `BR-4`, `BR-6`):**
  - Split supervised rows strictly in time order (never shuffled) into contiguous Train (`70%`), Validation (`15%`), and Test (`15%`, remaining tail rows so sizes sum to total rows).
  - Phase 1 (Validation & model selection): Fit all preprocessors and models strictly on Train (`70%`), evaluate `MAE`, `RMSE`, `MAPE`, and directional accuracy (`sign(ŷ_{t+1} - Close_t) == sign(Close_{t+1} - Close_t)`) on Validation (`15%`), and select the best model by lowest Validation `MAE` (tie-breaking deterministically).
  - Phase 2 (Out-of-sample Test evaluation): Refit preprocessors and models strictly on Train + Validation (`85%`), evaluate `MAE`, `RMSE`, `MAPE`, and directional accuracy on Test (`15%`), and capture per-date out-of-sample Test actual and predicted trajectories for all three models.
  - Phase 3 (Next-day inference): Refit on all supervised rows (`100%`) and predict `T+1` close from `inference_features`.
- **Zero preprocessing leakage:** Perturbing Validation or Test feature rows or targets must never change Train-only imputer/scaler statistics or predictions; perturbing Test feature rows or targets must never change Train+Validation imputer/scaler statistics, Validation metrics, or model selection.
- **CLI integration & structured reporting (`BR-6`, `BR-8`):**
  - Default `stock-pred --ticker <TICKER>` (3-year `yfinance` or cached dataset) executes feature engineering, `70/15/15` evaluation across all three models, and next-day forecasting, printing a concise Train/Validation/Test comparison summary, next-day forecasts, and the non-advisory notice (`BR-8`) before exiting `0`.
  - Expose `--feature-groups` (comma-separated subset of `technical,fundamental,macro`, defaulting to all three) for feature ablation and optional `--output-csv <path>` to write out-of-sample Test actual vs. predicted trajectories across all three models (with `..` traversal rejection).
  - Write `--output-json` containing backward-compatible top-level forecast fields (`ticker`, `last_trading_date`, `last_close`, `predicted_close`, `model_name`, `disclaimer`) populated from the Validation-selected best model, plus `selected_model`, `split_sizes` (`train`, `validation`, `test`), `feature_groups`, and `models` entries with Validation/Test metrics and next-day forecasts for all three models.
  - Passing `--input <csv-path>` preserves Spec 0001's lightweight Date/Close CSV path (`>= 2` rows, `NaiveBaseline`).
- **Fail-fast validation & architectural isolation:** Reject invalid model/evaluation parameters (e.g., invalid split ratios not summing cleanly or producing empty splits, insufficient supervised rows for non-empty Train/Validation/Test splits, unsafe output paths containing `..`, unknown `--feature-groups`) with typed `StockPredictionError` and concise `stderr` output (never raw stack traces). Keep `models` and `evaluation` free of `yfinance`/network/disk I/O and forbidden sibling imports; keep `reporting` model-free and `cli` orchestration-only.

## User experience
none — no user interface (CLI-only tool; command options, multi-model comparison summary, JSON/CSV outputs, and error states are specified in Requirements and Acceptance criteria).

## Constraints & out of scope
- Sensitive area: None (`docs/domain.md`).
- **Supersedes `0002/AC-1` default CLI behavior:** Default `stock-pred --ticker <TICKER>` (without `--input`) upgrades from `0002/AC-1`'s temporary `NaiveBaseline`-only forecast to full multi-model (`NaiveBaseline`, `Ridge`, `HistGradientBoostingRegressor`) `70/15/15` evaluation and forecasting; `--input <csv-path>` preserves Spec 0001 CSV behavior (`>= 2` rows, `NaiveBaseline`).
- New third-party dependency `scikit-learn` must be pinned in `uv.lock` and reviewed per `docs/security.md`.
- Known modeling trade-off (`docs/conventions.md`): `HistGradientBoostingRegressor` cannot extrapolate beyond historical training target highs — always evaluated and reported alongside `Ridge` and `NaiveBaseline`.
- **Out of scope (deferred to subsequent specs):**
  - Headless `matplotlib` PNG model comparison charts (actual vs. predicted curves and metric comparison bars) (Spec 0005).
  - Hyperparameter grid search / AutoML, expanding walk-forward cross-validation, deep learning (LSTM/transformers), multi-ticker portfolios, web UI/API, and trade execution.

## Acceptance criteria
- [ ] AC-1 — `NaiveBaseline`, `Ridge`, and `HistGradientBoostingRegressor` fit deterministically (fixed `random_state`) on `SupervisedDataset` rows, handle `NaN` pre-first-quarter fundamental features cleanly without errors, and produce finite next-day closing price forecasts from the inference row.
- [ ] AC-2 — Chronological `70/15/15` evaluation splits supervised rows strictly in time order (never shuffled) into contiguous Train (`70%`), Validation (`15%`), and Test (`15%`) windows, selects the lowest Validation `MAE` model strictly on Train→Validation without touching Test, refits on Train+Validation (`85%`), evaluates all three models on identical out-of-sample Test dates, and computes exact `MAE`, `RMSE`, `MAPE`, and directional accuracy side by side with `NaiveBaseline`.
- [ ] AC-3 — Zero preprocessing leakage proof: perturbing Validation/Test feature rows or targets produces bit-for-bit identical Train-fit imputer/scaler statistics and predictions, and perturbing Test rows/targets produces bit-for-bit identical Validation metrics and Train+Validation imputer/scaler statistics.
- [ ] AC-4 — Default `stock-pred --ticker <TICKER>` (without `--input`) executes ingestion, feature engineering (honoring `--feature-groups`, default `technical,fundamental,macro`), `70/15/15` evaluation, and multi-model next-day forecasting, prints all three models' Validation/Test metrics and forecasts plus the `BR-8` disclaimer to `stdout`, and exits `0`; `--input <csv-path>` preserves Spec 0001 CSV behavior (`>= 2` rows, `NaiveBaseline`).
- [ ] AC-5 — `--output-json` writes deterministic JSON containing backward-compatible top-level forecast fields (lowest Validation `MAE` model) plus `split_sizes`, `feature_groups`, and all three models' forecasts and Validation/Test metrics; optional `--output-csv` writes deterministic Test out-of-sample actual vs. predicted rows across all three models and rejects directory traversal (`..`) before writing.
- [ ] AC-6 — Invalid evaluation/CLI inputs (e.g., invalid split ratios, insufficient rows for non-empty Train/Validation/Test splits, unknown `--feature-groups`, or unsafe `--output-json`/`--output-csv` path) fail fast with typed `StockPredictionError`, concise `stderr` output (no stack trace), and non-zero exit code.
- [ ] AC-7 — Repeated runs on identical datasets with the same `random_state` produce identical Validation/Test metrics, out-of-sample Test trajectories, next-day forecasts, terminal summaries, and JSON/CSV files.
- [ ] AC-8 — Architecture boundary tests confirm `models/` and `evaluation/` never import `yfinance` or forbidden sibling modules and `reporting/` never imports `models/`; `./scripts/check --fast` and `./scripts/check` (including a full-only 756-day offline end-to-end multi-model CLI + `70/15/15` integration test) pass offline with `Residue: clean (fast + full)`.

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
| Fix rounds | 0 |
| Review findings: real / noise / deferred | 0 / 0 / 0 |
| Regressions introduced | 0 |
| Bugs escaped to production | 0 |
