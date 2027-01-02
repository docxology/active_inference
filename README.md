# Active Inference Knowledge Environment

This repository brings together Active Inference learning material and Python
tools for local knowledge repositories, prerequisite graphs, and finite
simulations. The implemented Python surfaces support small educational
examples and software checks.

- [Documentation](docs/README.md)
- [Development versions and release history](docs/guides/versioning-and-releases.md)
- [Set up and run the offline example](docs/QUICK_START.md)
- [Knowledge repositories and learning paths](docs/knowledge-workflow.md)
- [Finite simulation and its outputs](docs/simulation-workflow.md)
- [Design reference](docs/reference/README.md)
- [Manuscript source](docs/manuscript/README.md)
- [Contributing](docs/CONTRIBUTING.md) and [maintenance backlog](docs/TODO.md)

The offline workflow supports Python 3.11 through 3.15. The example builds a
course and graph from synthetic lessons and runs a seeded categorical simulation.
It produces a JSON receipt and a manuscript figure.

[Citation metadata](CITATION.cff) · [MIT License](LICENSE)

## Tests

Run `uv sync --dev` and `make test` (or `uv run python -m pytest tests/`) to execute the test suite; see [docs/verification.md](docs/verification.md) and `Makefile` targets `lint`, `test-unit`, and `test-all`.
