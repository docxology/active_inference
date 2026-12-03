# Render the manuscript

The [canonical source](https://github.com/docxology/active_inference/tree/main/docs/manuscript)
uses numbered Markdown sections, paper metadata, a LaTeX preamble and BibTeX.
The teaching results and figure come from the actual local fixture.

Prepare the native artifacts from an isolated checkout whose directory is named
`active_inference` on disk so Stage 04 can find `active_inference_combined.pdf`.

```bash
uv sync --locked
uv run --no-sync python scripts/generate_manuscript_evidence.py
export PROJECT_ROOT="$(pwd -P)"
export SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)"
```

The export sets the render timestamp from the project commit. Use a separate
Template checkout for the renderer. The verified toolchain uses CPython
3.14.10, Pandoc 3.14, pandoc-crossref v0.3.26b, XeLaTeX and BibTeX.
[Template setup guide at the renderer revision](https://github.com/docxology/template/blob/87704feae0a4490ef7dad9c931d268e8c30273c2/docs/guides/startup-and-setup.md)

```bash
export TEMPLATE_ROOT=/path/to/template
git -C "$TEMPLATE_ROOT" switch --detach 87704feae0a4490ef7dad9c931d268e8c30273c2
cd "$TEMPLATE_ROOT"
uv sync --locked --no-dev --python 3.14.10
mkdir -p projects/working
ln -s "$PROJECT_ROOT" projects/working/active_inference
uv run --no-sync python scripts/pipeline/stage_03_render.py --project working/active_inference
uv run --no-sync python scripts/pipeline/stage_04_validate.py --project working/active_inference
```

The project checkout receives `output/pdf/active_inference_combined.pdf`,
`output/web/index.html`, and the reports under `output/reports/`.
Review the teaching figure and citations in both rendered editions.
`rendered_provenance.json` binds the validated source, configuration, and
output artifacts.
