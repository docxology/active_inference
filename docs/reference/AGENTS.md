# Maintain the design reference

Follow the [documentation instructions](../AGENTS.md) and use the
[reference map](README.md) to keep each earlier design connected to its current
workflow.

- Preserve the context of the original designs. Put current commands and
  supported behavior in the maintained [documentation guides](../README.md).
- Check claims about lesson loading, graph queries and model replay against
  the Python implementation and the outputs of the
  [teaching fixture](../../scripts/generate_manuscript_evidence.py).
- Keep historical reference pages available in the repository. Keep the
  Sphinx navigation focused on the pages listed in [conf.py](../conf.py).

Check the map links from `docs/reference/` and run the Sphinx warning check
from the repository root after editing the navigation.

```bash
uv sync --locked --extra docs
uv run --no-sync python scripts/check_ratchets.py sphinx
```

For changes to examples or evidence, run the focused tests and replay the
fixture using the [contributor checks](../CONTRIBUTING.md).
