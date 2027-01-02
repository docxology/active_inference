# Versioning and releases

The development version is `2027.01.02`. It follows calendar versioning
(`YYYY.MM.DD`, with an optional positive `.N` for another revision on the
same day). The [0.3.0 release](../releases/v0.3.0.md) retains its original
version and date of 2026-12-26.

Use the padded date in `pyproject.toml`, `active_inference.__version__`,
`CITATION.cff`, `codemeta.json` and the manuscript configuration. Python
normalizes the version to `2027.1.2` in installed distribution metadata
and `uv.lock`. Research summaries report the installed version when
available and fall back to the source spelling in an unpackaged checkout.

Keep the numbered [changelog](../../CHANGELOG.md) entry marked `(planned)`
and the manuscript marked `unreleased` until publication. Leave the
citation release date unset during development.

Before publishing, regenerate derived docs, run the [checks](../verification.md)
and add release notes under `docs/releases/`. Record the actual release date
in the changelog and citation. Tag only with maintainer authorization. Never
move or delete tags or minted DOIs.
