# Spec 0007 — Leak-Free Variance & Correlation Feature Filter and Retained-Features Chart

- Status: In progress
- Mode: lite
- Plan: `specs/plans/0007-plan.md`
- Self-critique: done (all clarification questions resolved by human decision)

## Intent
Add a deterministic, strictly training-window-only variance and pairwise correlation feature filter (`BR-4`) enabled by default on `stock-pred` (`min_variance=1e-12`, `max_correlation=0.95`, disableable via `--no-feature-filter`) that eliminates constant/near-zero-variance columns and redundant collinear indicators before fitting `Ridge` and `HistGradientBoostingRegressor`. Record every surviving and dropped feature (with drop reason: `low_variance` or `high_correlation`) inside `MultiModelForecastReport` and `--output-json`, and render a new headless PNG chart (`<ticker_lower>_retained_features.png`) inside `--charts-dir` visualizing the surviving features grouped by family (`technical`, `fundamental`, `macro`) so users can directly inspect which features remained and compare filtered vs. unfiltered forecast metrics. Wrapper/iterative feature selection (RFE, Lasso/L1, permutation pruning) and automated hyperparameter search remain deliberately out of scope.

## Requirements
- **Leak-free variance & correlation filter (`BR-4`):** Fit strictly on the active training split (`Train` in Phase 1, `Train+Val` in Phase 2, `100%` supervised rows in Phase 3 — never on Validation or Test rows), then apply the learned surviving column mask identically to Validation, Test, and inference feature vectors:
  - Drop columns whose non-`NaN` variance inside the active training window is `<= min_variance` (including all-`NaN` columns, recorded as `low_variance`).
  - Rank surviving columns deterministically by descending training-window absolute Pearson correlation against `Close[t+1]` (`|corr(feature, Close[t+1])|`, breaking ties by original column index), and greedily drop any lower-ranked candidate whose pairwise `|Pearson r|` with an already-kept feature exceeds `max_correlation` (recorded as `high_correlation` with `correlated_with`).
  - Enable filtering by default (`min_variance=1e-12`, `max_correlation=0.95`) and expose `--min-variance`, `--max-correlation`, and `--no-feature-filter` on `stock-pred` for direct filtered vs. unfiltered comparisons.
- **Retained features reporting & new headless PNG chart (`BR-7`, `BR-8`):**
  - Include retained feature names, family groups, training target correlations, and dropped feature entries (`name`, `group`, `reason`, `correlated_with`) in `MultiModelForecastReport`, terminal comparison summary, and `--output-json` (`feature_selection`).
  - When `--charts-dir <dir>` is supplied, render `<ticker_lower>_retained_features.png` via headless OOP `Figure` + `FigureCanvasAgg` (zero `matplotlib.pyplot`) displaying horizontal bars for all retained features color-coded by family (`technical`, `fundamental`, `macro`), ordered by training-window `|corr(feature, Close[t+1])|`, with retained/dropped count summary and `BR-8` non-advisory footer.
- **Fail-fast validation & architectural isolation:**
  - Reject invalid thresholds (`min_variance < 0`, `max_correlation <= 0` or `> 1`, non-finite values), fail fast with `DataValidationError` if zero features survive filtering, and reject filter flags (`--no-feature-filter`, `--min-variance`, `--max-correlation`) combined with `--input <csv-path>`.
  - Preserve strict module boundaries: `reporting/` never imports `models/`, `evaluation/`, `data/`, `cli/`, `yfinance`, or `matplotlib.pyplot`; `evaluation/` performs zero disk/network I/O.

## User experience
none — no user interface (CLI-only tool; filter options, summary counts, JSON fields, `<ticker_lower>_retained_features.png`, and error states are defined in Requirements and Acceptance criteria).

## Constraints & out of scope
- Sensitive area: None (`docs/domain.md`).
- Zero new third-party dependencies required (uses existing locked `numpy`, `scikit-learn`, and `matplotlib` stack).
- **Extends `0004/AC-4` and `0005/AC-3`:** Enables training-window feature filtering by default on `stock-pred` (overridable via `--no-feature-filter`) and adds `<ticker_lower>_retained_features.png` alongside the two existing comparison charts under `--charts-dir` (`specs/done/` files remain immutable).
- **Out of scope:** Wrapper/embedded selection (`RFE`, `SelectFromModel`/Lasso `L1`, SHAP/permutation pruning), automated hyperparameter search, and feature-interaction engineering.

## Acceptance criteria
- [ ] AC-1 — Variance + correlation filtering eliminates zero/near-zero-variance columns and collinear pairs exceeding `max_correlation` deterministically, keeping higher target-correlation columns on redundant pairs and handling partial-`NaN` fundamental columns cleanly without errors.
- [ ] AC-2 — Zero leakage proof: perturbing Validation or Test feature rows/targets never changes the Train-fit filter mask, retained/dropped feature lists, or Validation predictions; perturbing Test rows/targets never changes Train+Validation mask, Validation metrics, or model selection.
- [ ] AC-3 — `MultiModelForecastReport`, stdout summary, and `--output-json` report retained feature names/groups, target correlations, and dropped features with explicit reasons (`low_variance` or `high_correlation`).
- [ ] AC-4 — Passing `--charts-dir <dir>` renders `<ticker_lower>_retained_features.png` offline via headless OOP `Figure`/`FigureCanvasAgg` (zero `pyplot`) alongside `<ticker_lower>_actual_vs_predicted.png` and `<ticker_lower>_metric_comparison.png`, with byte-identical repeated output and `BR-8` footer; omitting `--charts-dir` writes no PNG files.
- [ ] AC-5 — CLI flags (`--min-variance`, `--max-correlation`, `--no-feature-filter`) support direct filtered vs. unfiltered before/after comparisons cleanly and fail fast before data ingestion on invalid thresholds, all-dropped empty surviving sets, unsafe `--charts-dir`, or `--input` flag conflicts (`Error: ...`, zero traceback, non-zero exit).
- [ ] AC-6 — Reproducibility & architectural boundaries: repeated runs produce identical filtered feature lists, metrics, forecasts, JSON, and PNG bytes; AST boundary checks confirm `reporting/` never imports `models/`, `evaluation/`, `data/`, `cli/`, `yfinance`, or `matplotlib.pyplot`.
- [ ] AC-7 — `./scripts/check --fast` and `./scripts/check` (including a full-only 756-day offline integration test covering filtering + all 3 PNG charts) pass offline with `Residue: clean (fast + full)`.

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
