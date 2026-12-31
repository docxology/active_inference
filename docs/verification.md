# Verification — active_inference

Run from a clean checkout with Python 3.11–3.15:

```bash
uv sync --dev
uv sync --extra test
make lint
uv run python -m pytest tests/ -v --tb=short
uv run python -m pytest tests/ --cov=src/active_inference --cov-fail-under=99
```

The repository's `tests/` tree contains unit, knowledge, integration, performance, security, and utility suites; `.github/workflows/ci.yml` runs the coverage gate (`--cov-fail-under=99`) and the security suite. Pull requests use a single Python 3.11 test lane, while pushes and the nightly schedule run the Python 3.11/3.12 matrix; the dependency vulnerability scan is advisory and runs on the schedule, manual dispatch, and pushes to `main`. Manuscript sources live under `docs/manuscript/` with `config.yaml` listing the six ordered sections and `references.bib`; generated figures and simulation receipts are produced by the offline example described in `docs/QUICK_START.md`. The docxology standard checker verifies the docs/manuscript/API/versioning/CI contract.
