# Changelog

All notable changes to `active_inference` follow
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Development uses
calendar versions. The 0.3.0 release used
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2027.01.02] (planned)

### Changed

- Use calendar versions for the package, software citation and manuscript.
  The lockfile and installed distribution use the normalized Python spelling.
- Correct the repository links in the component documentation templates.
- Adopted the docxology public-repository standard surfaces: docs tree, real manuscript files list, CITATION version, API/guides, compliance profile, and CI/test documentation.

### Security

- Update the locked Pillow dependency from 13.0.0 to 13.1.0. The new version is
  outside the affected range listed for [CVE-2026-137940](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).
- Update the documentation stack to patched Docutils 0.23.2. Sphinx builds
  require Python 3.13–3.15. CI audits the locked dependencies on every
  supported Python version.

### Fixed

- Run finite categorical simulations with a local seed, explicit observation and
  transition laws, and a live UTC timestamp. Reject unsupported model types.
- Rank measured energy, time and cost from lowest to highest and measure
  baseline gains in the matching direction. Dictionary and JSON reports use
  live UTC timestamps and omit missing or nonfinite measurements.
- Resolve Sphinx toctree entries in the docs tree to existing documents and add
  a regression test for toctree targets.
- Run pull-request CI on a fast single-Python lane with job timeouts, uv cache
  configuration, a scheduled full matrix, and a scheduled advisory dependency
  audit while keeping blocking security tests.

## [0.3.0] - 2026-12-26

### Added

- Docxology public-repository standard surfaces: `docs/`, `docs/manuscript/`,
  `docs/api/`, `docs/guides/`, verification notes, citation metadata, tests/CI
  baseline, and version alignment.
