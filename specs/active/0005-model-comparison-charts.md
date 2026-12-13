# Spec 0005 — Headless Matplotlib Model Comparison Charts

- Status: In progress
- Mode: lite
- Plan: `specs/plans/0005-plan.md`
- Self-critique: done (all clarification questions resolved by human decision)

## Intent
Deliver headless, publication-clean model comparison charts (`BR-7`) on top of Spec 0004's `MultiModelForecastReport`, visualizing out-of-sample Test actual vs. predicted closing price trajectories and Test model error/directional metrics benchmarked against `NaiveBaseline`. Users running `stock-pred --ticker <TICKER> --charts-dir <dir>` receive two deterministic, ticker-prefixed PNG charts rendered completely offline without requiring a display server or global `pyplot` state, alongside `BR-8`'s non-advisory notice. Hyperparameter diagnostic plots, interactive HTML dashboards, and multi-ticker comparison overlays remain deliberately out of scope.

## Requirements
- **Actual vs. predicted price trajectory chart (`BR-7`, `BR-8`):** Given a validated `MultiModelForecastReport`, render a headless PNG plotting actual Test closing prices alongside predicted trajectories for `NaiveBaseline`, `Ridge`, and `HistGradientBoostingRegressor` over `test_dates`, with clear axis labels, legend, ticker/split title, and `BR-8` non-advisory footer.
- **Metric comparison bar chart (`BR-6`, `BR-7`):** Render a second headless PNG plotting strictly out-of-sample Test metrics (`MAE`, `RMSE`, `MAPE (%)`, and `Directional Accuracy (%)`) in a 2x2 bar layout across all three models side by side against `NaiveBaseline`.
- **Headless OOP rendering (`docs/architecture.md`):** Use `matplotlib`'s object-oriented `Figure` + `FigureCanvasAgg` (`Agg` backend semantics, never `matplotlib.pyplot`) so charts render cleanly in headless CI/terminal environments with zero GUI dependency or leaked global figure state.
- **CLI integration (`--charts-dir`) & safe file writing:**
  - Add optional `--charts-dir <dir>` to `stock-pred`. When supplied on a default `--ticker` run, generate `<ticker_lower>_actual_vs_predicted.png` and `<ticker_lower>_metric_comparison.png` inside `<dir>` (sanitized ticker stem), report their paths cleanly in stdout summary, and exit `0`; when omitted, generate no image files.
- **Fail-fast validation & architectural isolation:**
  - Reject `--charts-dir` paths containing directory traversal (`..`), empty/`.` paths, or pointing to an existing regular file before data ingestion or writing.
  - Reject `--charts-dir` when combined with `--input <csv-path>` (since `--input` preserves Spec 0001 lightweight `NaiveBaseline`-only forecasting without Test trajectories).
  - Validate non-empty aligned `test_dates`, `test_actuals`, `models`, and prediction lengths with typed `ReportingError`/`DataValidationError` (no stack traces on `stderr`).
  - Keep `reporting` strictly model-free (consuming `MultiModelForecastReport` only, never importing `models`, `data`, `cli`, `yfinance`, or `matplotlib.pyplot`).

## User experience
none — no user interface (CLI-only tool; chart generation option, file outputs, chart contents, and error states are defined in Requirements and Acceptance criteria).

## Constraints & out of scope
- Sensitive area: None (`docs/domain.md`).
- New third-party dependency `matplotlib` must be pinned in `uv.lock` and reviewed per `docs/security.md`.
- Headless environments without `$DISPLAY` or GUI backends must succeed without errors or warnings.
- **Out of scope:** Interactive charts (Plotly/HTML), GUI windows (`plt.show()`), candlestick/feature-importance/residual diagnostics, and multi-ticker chart overlays.

## Acceptance criteria
- [ ] AC-1 — Rendering the actual-vs-predicted chart produces a valid, non-empty PNG offline via headless OOP `Figure`/`FigureCanvasAgg` (`Agg`), containing Test actuals and predictions for `NaiveBaseline`, `Ridge`, and `HistGradientBoostingRegressor` plus `BR-8` non-advisory caption.
- [ ] AC-2 — Rendering the metric comparison chart produces a valid, non-empty PNG offline via headless OOP `Figure`/`FigureCanvasAgg`, comparing strictly out-of-sample Test `MAE`, `RMSE`, `MAPE (%)`, and `Directional Accuracy (%)` across all three models in a 2x2 subplot layout benchmarked against `NaiveBaseline`.
- [ ] AC-3 — `stock-pred --ticker <TICKER> --charts-dir <dir>` creates safe missing directories, writes `<ticker_lower>_actual_vs_predicted.png` and `<ticker_lower>_metric_comparison.png`, prints summary + chart paths + `BR-8` disclaimer, and exits `0`; omitting `--charts-dir` produces no PNG files.
- [ ] AC-4 — Unsafe `--charts-dir` (`..` traversal, empty path, or existing regular file), combining `--charts-dir` with `--input`, and empty/mismatched `MultiModelForecastReport` series fail fast before ingestion/writing with typed `StockPredictionError`, concise `stderr` (`Error: ...`, zero traceback), and non-zero exit code.
- [ ] AC-5 — Reproducibility & architectural isolation: identical `MultiModelForecastReport` inputs produce byte-identical PNG renders (`Agg` canvas dimensions and reproducible file bytes) with no leaked global `pyplot` state; AST boundary tests confirm `reporting/` never imports `models/`, `data/`, `cli/`, `yfinance`, or `matplotlib.pyplot`.
- [ ] AC-6 — `matplotlib` is declared in `pyproject.toml`, pinned in `uv.lock`, and executes cleanly without GUI/display libraries in CI and local headless runs.
- [ ] AC-7 — `./scripts/check --fast` and `./scripts/check` (including a full-only 756-day offline end-to-end CLI integration test generating both comparison PNGs) pass offline with `Residue: clean (fast + full)`.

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
| Review findings: real / noise / deferred | 1 / 0 / 1 |
| Regressions introduced | 0 |
| Bugs escaped to production | 0 |
