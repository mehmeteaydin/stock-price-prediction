# Backlog — deferred findings

Findings triaged as **defer**: real, but fixed later by decision (`workflows/feature-development.md`,
step 7) — a human's, or `auto` by the Approvals rule (a Low/Info finding still reported after
fix-2 lands here with `Deferred by: auto`). Nothing lands here without that decision; noise is rejected in the triage record, not parked here.

- A criterion moved out at the ship gate (R-08, `→ moved to B-<n>`) lands here too, by the
  human's ship decision; the entry names the spec and criterion.
- One entry per finding, newest last. Delete the entry in the commit of the work that closes it.
- An entry that grows into new behavior becomes a spec (`specs/active/`), not a fix.

<!-- Format (labels stay English):
- **B-<n>** — <finding, one line> — Source: spec <NNNN>, review round <n> (<file:line>) — Severity: <…>
  — Recommendation: <the reviewer's action> — Deferred by: <name, or auto>, <YYYY-MM-DD>, <why>
  A decision deferred at bootstrap (its REPORT) uses Source: bootstrap <YYYY-MM-DD>.
-->

- **B-1** — AST `ImportFrom` helper ignores `from pkg import submod` form (e.g., `from matplotlib import pyplot`) — Source: spec 0005, review round 1 (`tests/test_architecture_boundaries.py:73-74`) — Severity: Low — Recommendation: record `f"{node.module}.{alias.name}"` in `_imported_targets` — Deferred by: auto, 2026-12-13, current `reporting/` code only imports `Figure` and `FigureCanvasAgg` and runtime tests verify `matplotlib.pyplot` is absent from `sys.modules`
- **B-2** — `_dist_stats_dict` uses `object` typing with local import and runtime `assert` narrowing — Source: spec 0008, review round 1 (`src/stock_price_prediction/reporting/formatter.py:257-262`) — Severity: Low — Recommendation: import `MetricDistributionStats` at module top and type parameter directly — Deferred by: auto, 2026-12-19, non-blocking style cleanup passing `mypy --strict`
- **B-3** — Stale docstring on `evaluate_and_forecast` still mentions 3 models instead of 5 — Source: spec 0008, review round 1 (`src/stock_price_prediction/evaluation/runner.py:79`) — Severity: Low — Recommendation: update docstring to list `NaiveBaseline`, `Ridge`, `HistGradientBoostingRegressor`, `RandomForest`, and `MLP` — Deferred by: auto, 2026-12-19, docstring-only drift with zero runtime impact
- **B-4** — `multi-seed` leakage test verifies variance behavior without direct `Test`-window perturbation assertion — Source: spec 0008, review round 1 (`tests/test_evaluation.py:506-517`) — Severity: Info — Recommendation: add explicit `Test`-row perturbation assertion in `multi-seed` mode matching `walk-forward` symmetry — Deferred by: auto, 2026-12-19, `benchmark.py:168-183` slices strictly `[:split.val_end]` before fitting filter and models
