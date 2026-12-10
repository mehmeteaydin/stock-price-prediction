# Security

## Secrets
- Secrets never enter the repo, specs, prompts, or chat. `.env` is gitignored; provide `.env.example` if environment configuration is ever introduced.
- Agents never print secret values, even when debugging.
- v1 uses public `yfinance` market data with zero API keys or credentials.

## Input & output
- Validate ticker symbols at the `cli` and `data` boundary against a strict allowlist pattern (`^[A-Z0-9.\-^=]{1,12}$`).
- Validate output and cache file paths to prevent directory traversal or unintended writes outside configured output/cache locations.
- Never leak raw Python tracebacks, internal environment variables, or filesystem details in user-facing CLI errors for expected `StockPredictionError` failures.

## AuthN / AuthZ
- None — local single-user CLI operating on public market data with no network server, user accounts, or PII.

## Dependencies
- All runtime and development dependencies are pinned in `uv.lock` once initialized.
- Adding a new third-party dependency requires an approved spec/plan and a check of license compatibility, active maintenance, and known CVEs.

## Review lens
Security is a mandatory dimension of every independent review (see `prompts/review.md`), not a
separate afterthought phase.
