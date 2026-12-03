# Maintain the Active Inference manuscript

- Use the [methods](02_methods.md), [results](03_results.md), and
  [discussion](04_discussion.md) together when revising claims about the
  synthetic course, in-memory prerequisite graph, or categorical replay.
  Check those claims against the teaching fixture and figure produced by the
  [evidence script](../../scripts/generate_manuscript_evidence.py). For reader
  navigation through the educational material, use the
  [knowledge workflow](../knowledge-workflow.md).
- Follow the [pinned manuscript build](../manuscript-build.md) from an
  isolated checkout named `active_inference`. Check
  `output/data/teaching_fixture.json`, then review the teaching figure and
  citations in the PDF and HTML alongside the validation reports.
- Keep publication metadata and formats in [config.yaml](config.yaml),
  LaTeX additions in [preamble.md](preamble.md), and citation entries in
  [references.bib](references.bib).
