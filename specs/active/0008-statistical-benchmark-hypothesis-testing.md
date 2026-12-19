# Spec 0008 — Multi-Model Repeated Statistical Benchmark and Hypothesis Testing

- Status: In progress
- Mode: lite
- Plan: `specs/plans/0008-plan.md`
- Self-critique: done (model roster, repeated-run protocol, and statistical tests confirmed by human decision)

## Intent
Expand the forecasting model roster from 3 to 5 distinct classical ML families (`NaiveBaseline`, `Ridge`, `HistGradientBoostingRegressor`, `RandomForest`, and `MLP`) and add a leak-free repeated experimental benchmark mode (`--benchmark-runs <N>`, defaulting to `30` when requested as a count such as `20` or `30`, in `walk-forward` or `multi-seed` mode) with formal statistical analysis and hypothesis testing. Users need rigorous evidence showing whether observed model performance gains are statistically genuine or due to chance, and how the leading models compare head-to-head: descriptive statistics (`mean`, `std`, `median`, `iqr`, `min`, `max`, `95% CI`), Shapiro-Wilk normality check, Friedman omnibus test, pairwise paired Wilcoxon signed-rank tests with Holm-Bonferroni correction and Cohen's `d` effect size, Diebold-Mariano HAC forecast error tests on daily out-of-sample error series, and one-sided Directional Accuracy Binomial tests ($H_0: p = 0.50$). Benchmark reporting emits deterministic stdout, JSON, and CSV summaries plus two headless PNG visualizations (`<ticker_lower>_model_distributions.png` and `<ticker_lower>_hypothesis_matrix.png`). Deep learning sequence models (LSTM, GRU, Transformers), automated hyperparameter search, and live trading execution remain deliberately out of scope.

## Requirements
- **5-model roster (`models/`):**
  - Retain `NaiveBaseline`, `Ridge`, and `HistGradientBoostingRegressor` unchanged in contract, and add `RandomForest` (`RandomForestRegressor`) and `MLP` (`MLPRegressor`) behind the uniform `SupervisedForecastModel` interface.
  - Fit any imputation and scaling strictly inside each model's training window (`BR-4`), handle `NaN` features cleanly without runtime errors, and honor deterministic `random_state` seeding (identical predictions for equal seeds; distinct predictions across seeds on stochastic splits for `RandomForest` and `MLP`).
  - Keep single-run default `stock-pred` (without `--benchmark-runs`) fast and backward-compatible while evaluating all 5 models cleanly.
- **Repeated benchmark protocols (`evaluation/`, `cli/`):**
  - Expose `--benchmark-runs <N>` (e.g. `20` or `30`, minimum `5`), `--benchmark-mode <walk-forward|multi-seed>` (default `walk-forward`), and `--alpha <float>` (default `0.05`).
  - **`walk-forward` (default):** Execute `N` chronological expanding-window out-of-sample folds across the end of the 3-year series with incrementing seed `random_state = base_seed + run_idx`; inside every fold re-fit the feature filter, model imputers/scalers, and all 5 models strictly on pre-fold historical rows (`BR-3`, `BR-4`), producing `N` paired metric observations (`MAE`, `RMSE`, `MAPE`, `DirAcc`) per model and concatenated daily out-of-sample prediction/actual error series.
  - **`multi-seed`:** Execute `N` distinct `random_state` seeds (`base_seed + run_idx`) on the fixed chronological 70/15/15 split to measure initialization and sampling variance explicitly; deterministic zero-variance models (`NaiveBaseline`, `Ridge`) are reported cleanly without errors or `NaN`s.
- **Statistical analysis & hypothesis testing (`evaluation/`):**
  - For each model across the `N` paired runs, compute descriptive statistics: `mean`, `std`, `median`, `iqr`, `min`, `max`, and `95% CI` (parametric/normal-or-t-based interval, handling zero-variance series cleanly).
  - Run **Shapiro-Wilk** normality checks on each model's `MAE` run distribution (skipping cleanly with deterministic indicator when variance is zero).
  - Run the **Friedman omnibus test** across all `k >= 3` models on paired per-run `MAE` values to assess overall performance differences without normality assumptions.
  - Run **pairwise paired Wilcoxon signed-rank tests** comparing every model pair (including leading models vs. each other and vs. `NaiveBaseline`), apply **Holm-Bonferroni** family-wise error correction across all pairs at significance level `alpha`, and compute **Cohen's `d`** effect size (reporting `p_raw`, `p_holm`, `effect_size`, and `significant`).
  - Run the **Diebold-Mariano (DM)** forecast accuracy test with Newey-West HAC variance adjustment on paired daily out-of-sample squared-error loss differentials across model pairs.
  - Run a one-sided **Binomial test** ($H_0: p = 0.50$, $H_1: p > 0.50$) on pooled out-of-sample directional accuracy hits vs. total non-zero actual moves for each non-baseline model (and gracefully handle `NaiveBaseline` or empty hit series).
  - Handle constant, identical, or zero-difference pairs gracefully with finite deterministic statistics (`p = 1.0`, `effect_size = 0.0`, no `NaN` or exceptions).
- **Benchmark reporting & two new headless PNG charts (`reporting/`):**
  - Emit deterministic stdout summary, `--output-json`, and `--output-csv` containing per-model descriptive statistics, raw per-run metric records, omnibus Friedman result, pairwise Wilcoxon/Holm-Bonferroni matrix, Diebold-Mariano results, Binomial directional test results, and the `BR-8` non-advisory disclaimer.
  - When `--charts-dir <dir>` is supplied in benchmark mode, render two headless OOP `Figure` + `FigureCanvasAgg` PNG charts (zero `matplotlib.pyplot`, fixed metadata for byte-identical determinism, `BR-8` footer):
    - `<ticker_lower>_model_distributions.png`: side-by-side MAE and RMSE boxplots overlaid with jitter-free/deterministic per-run scatter markers across all 5 models.
    - `<ticker_lower>_hypothesis_matrix.png`: annotated pairwise Holm-Bonferroni adjusted `p`-value heatmap highlighting statistically significant differences (`p_holm < alpha`).
  - Omitting `--charts-dir` writes zero PNG files.
- **Fail-fast CLI validation & architectural boundaries:**
  - Reject `--benchmark-runs < 5`, `--alpha <= 0` or `>= 1` or non-finite values, `--benchmark-mode` supplied without `--benchmark-runs`, `--alpha` supplied without `--benchmark-runs`, benchmark flags paired with `--input <csv-path>`, or insufficient history for the requested `N` walk-forward folds before provider ingestion/training (`Error: ...`, non-zero exit code, zero traceback).
  - Preserve strict module boundaries: `reporting/` never imports `models/`, `evaluation/`, `data/`, `cli/`, `yfinance`, or `matplotlib.pyplot`; `evaluation/` and `models/` perform zero network or disk I/O.

## User experience
none — no user interface (CLI-only tool; benchmark options, statistical output schemas, PNG charts, and fail-fast error states are defined in Requirements and Acceptance criteria).

## Constraints & out of scope
- Sensitive area: None (`docs/domain.md`).
- Zero new third-party dependencies required: builds strictly on the existing locked Python 3.13 stack (`numpy`, `scipy`, `scikit-learn`, `matplotlib`).
- **Extends `0004` and `0005`:** Adds `RandomForest` and `MLP` models to single-run evaluation and introduces optional benchmark mode (`--benchmark-runs`) plus two statistical charts (`specs/done/` files remain immutable).
- **Out of scope:** Deep learning sequence architectures (`LSTM`, `GRU`, `Transformer`), automated hyperparameter optimization (grid/random/Bayesian search), multi-ticker portfolio benchmarking, and live/paper trade execution.

## Acceptance criteria
- [ ] AC-1 — `RandomForest` and `MLP` models train with train-only preprocessing, handle `NaN` inputs cleanly, respect `random_state` reproducibility (identical output for equal seeds, distinct stochastic predictions across seeds where applicable), and integrate cleanly into the 5-model evaluation report alongside `NaiveBaseline`, `Ridge`, and `HistGradientBoostingRegressor`.
- [ ] AC-2 — Leak-free repeated benchmark (`walk-forward` and `multi-seed` modes) produces `N` paired metric runs per model; perturbing any future fold or test window never alters earlier folds' feature filter masks, scalers, predictions, or metrics (`BR-3`, `BR-4`).
- [ ] AC-3 — Statistical analysis computes accurate descriptive stats (`mean`, `std`, `median`, `iqr`, `min`, `max`, `95% CI`), Shapiro-Wilk normality check, Friedman omnibus test, pairwise paired Wilcoxon signed-rank tests with Holm-Bonferroni adjusted `p`-values and Cohen's `d` effect size, Diebold-Mariano Newey-West HAC test on daily error series, and one-sided Directional Accuracy Binomial test ($H_0: p = 0.50$), handling constant/zero-difference pairs cleanly without `NaN` or exceptions.
- [ ] AC-4 — Benchmark CLI outputs (stdout summary, `--output-json`, `--output-csv`) deterministically report all 5 models' summary statistics, raw per-run scores, omnibus and pairwise hypothesis test verdicts, Diebold-Mariano and Binomial results, and the `BR-8` non-advisory notice.
- [ ] AC-5 — Passing `--charts-dir <dir>` in benchmark mode renders reproducible headless OOP `<ticker_lower>_model_distributions.png` and `<ticker_lower>_hypothesis_matrix.png` (zero `matplotlib.pyplot`, `BR-8` footer, byte-identical repeated output); omitting `--charts-dir` writes no PNG files.
- [ ] AC-6 — CLI validation rejects `--benchmark-runs < 5`, invalid/non-finite `--alpha`, `--benchmark-mode`/`--alpha` without `--benchmark-runs`, `--input` combined with benchmark flags, unsafe `--charts-dir`, or insufficient history for `N` folds before ingestion/training (`Error: ...`, zero traceback, non-zero exit); AST boundary checks enforce `reporting/` and `evaluation/` isolation.
- [ ] AC-7 — `./scripts/check --fast` and `./scripts/check` (including an offline slow integration test executing `--benchmark-runs 20` on 756-day data and verifying statistical JSON/CSV and both PNG charts) pass offline with `Residue: clean (fast + full)`.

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
