# Conventions

## Language
- Chat language (interviews, sessions): Turkish (`chat=tr`)
- Document language (docs/, specs, plans, ADRs, review and verify reports): English (`docs=en`)
- Always English (protocol, not prose): ANEW core files, template headings and field labels,
  `Status:` values (Draft / Approved / In progress / Shipped), `Approved by / on:`, `Source:`.
- Code identifiers, branch names, commit messages: English
- Agent messages (handoff summaries, refusals, `Next:` lines): Turkish (`chat=tr`); command names, file
  paths and protocol fields verbatim.

## Language & framework versions
- Runtime: Python `3.13` (`>=3.13,<3.14`), managed with `uv` (`uv.lock` committed once the walking skeleton creates `pyproject.toml`).
- Core libraries: `pandas`, `numpy`, `scikit-learn` (`Ridge`, `HistGradientBoostingRegressor`), `yfinance`, `matplotlib`.
- Quality & test tooling: `ruff`, `mypy`, `pytest`.

## Naming
- Follow PEP 8: `snake_case` for modules, functions, and variables; `PascalCase` for classes, DTOs, and exceptions; `UPPER_SNAKE_CASE` for constants.
- Source layout: `src/stock_price_prediction/<module>/` (`data`, `features`, `models`, `evaluation`, `reporting`, `cli`).
- Tests layout: `tests/` mirroring modules (`test_<module>.py`, e.g., `test_features.py`, `test_anti_leakage.py`); full-only integration suites marked with `@pytest.mark.slow`.
- Branches & commits: per `docs/git.md`.

## Error handling
- Single typed exception hierarchy rooted at `StockPredictionError`: `DataFetchError`, `DataValidationError`, `InsufficientHistoryError`, and `ReportingError`.
- `cli` catches `StockPredictionError`, prints a concise actionable message to `stderr` (never raw tracebacks for expected failures), and exits with a non-zero status code.

## Data rules
- Prices, engineered features, and evaluation metrics use `float64` (`numpy`/`pandas`); round to 2 decimal places only at presentation/reporting boundaries.
- Daily trading dates are normalized at the `data` boundary to timezone-naive UTC-normalized ascending unique dates.
- Stochastic estimators and synthetic test generators always take an explicit `random_state` (default `42`).

## Known traps
- `yfinance` `yf.download` returns MultiIndex columns in recent releases — flatten and validate canonical OHLCV columns explicitly in `data` — from bootstrap.
- Tree regressors (`HistGradientBoostingRegressor`) cannot extrapolate beyond the maximum historical training price — always evaluate and plot alongside `Ridge` and `NaiveBaseline` — from bootstrap.
- `matplotlib` opens interactive GUI windows on macOS unless forced headless — set `MPLBACKEND=Agg` / `matplotlib.use("Agg")` in `reporting` and test harnesses — from bootstrap.
- `yfinance` `ticker.info` returns current-day snapshot fundamentals only — never broadcast onto historical rows; use dated quarterly statements with reporting-lag forward-fill — from bootstrap.

## Enforced by tooling
- Planned for `scripts/check.conf` (activated in the walking skeleton): `ruff check`, `ruff format --check`, `mypy`, and `pytest` (unit, anti-leakage, and AST/import-boundary tests in `[fast]`; slow walk-forward & chart integration tests in `full`).
