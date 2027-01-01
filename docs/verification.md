# Verification — active_inference

Run from a clean checkout with Python 3.11–3.15:

```bash
uv sync --dev
uv sync --extra test
make lint
uv run python -m pytest tests/ -v --tb=short
uv run python -m pytest tests/ --cov=src/active_inference --cov-fail-under=99
```

Run the Sphinx warning check on Python 3.13 through 3.15. The command below
selects the minimum supported documentation interpreter.

```bash
uv run --locked --python 3.13 --extra docs python scripts/check_ratchets.py sphinx
```

Pull requests run the coverage gate (`--cov-fail-under=99`) on Python 3.11.
Pushes, scheduled runs and manual runs test Python 3.11 and 3.12. CI also
requires the security suite and a Python 3.13 Sphinx warning check.

The advisory dependency scan runs nightly, on manual dispatch and on pushes
to `main`. It audits the hash-pinned lock with all extras on each Python
version from 3.11 through 3.15. Documentation dependencies apply on 3.13 and
later. To reproduce one audit locally, select the matching interpreter for
both commands.

```bash
requirements="$(mktemp)"
uv export --locked --python 3.15 --all-extras --no-emit-project --format requirements.txt -o "$requirements"
uvx --python 3.15 pip-audit --disable-pip --require-hashes --progress-spinner off -r "$requirements"
rm -f "$requirements"
```

The repository's `tests/` tree contains unit, knowledge, integration, performance, security, and utility suites.

Manuscript sources live under `docs/manuscript/` with `config.yaml` listing the six ordered sections and `references.bib`; generated figures and simulation receipts are produced by the offline example described in `docs/QUICK_START.md`. The docxology standard checker verifies the docs/manuscript/API/versioning/CI contract.
