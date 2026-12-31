# Contributing

Keep operational instructions under [docs](README.md) and the paper sources
under `docs/manuscript/`. Retain conceptual lessons and machine-readable
examples in their source trees. Component README files can point readers
to the appropriate guide.

## Running tests

From the repository root, install the locked test dependencies.

```bash
uv sync --locked --extra dev --extra test
```

The root [Makefile](../Makefile) provides these commands.

| Command | Scope |
| --- | --- |
| `make test` | Full test suite |
| `make test-unit` | Unit tests |
| `make test-integration` | Integration tests |
| `make test-knowledge` | Knowledge content tests |
| `make test-coverage` | Full suite with coverage |

To run one module, pass its path as `FILE`.

```bash
make test-specific FILE=tests/unit/test_knowledge_repository.py
```

## Documentation checks

Run the checks relevant to a documentation or teaching example change from
the repository root.

```bash
uv sync --locked --extra test
uv run --no-sync python -m pytest tests/unit/test_knowledge_repository.py tests/unit/test_platform_knowledge_graph.py tests/unit/test_cov_research_simulations.py
uv run --no-sync python scripts/generate_manuscript_evidence.py
```

Sphinx documentation builds require Python 3.13 through 3.15. The `docs`
extra installs Sphinx and its dependencies within that range.

```bash
uv run --locked --python 3.13 --extra docs python scripts/check_ratchets.py sphinx
```

Use the repository's existing Python test and style gates for changes to the
runtime. Include the actual check results in your pull request. For manuscript
edits, follow the [pinned rendering workflow](manuscript-build.md).

The [Code of Conduct](https://github.com/docxology/active_inference/blob/main/docs/code_of_conduct.rst)
applies to contributions.
