"""Regression tests for unresolved Sphinx toctree entries in docs/."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
TOCTREE = re.compile(r"^(?P<indent>\s*)\.\. toctree::\s*$")


def _toctree_entries(path: Path) -> list[str]:
    """Return toctree entries from a reStructuredText document."""
    entries: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        match = TOCTREE.match(lines[index])
        if match is None:
            index += 1
            continue
        indent = len(match.group("indent"))
        index += 1
        while index < len(lines):
            line = lines[index]
            if not line.strip():
                index += 1
                continue
            line_indent = len(line) - len(line.lstrip())
            if line_indent <= indent:
                break
            stripped = line.strip()
            if not stripped.startswith(":"):
                entries.append(stripped)
            index += 1
    return entries


def _target_exists(source: Path, entry: str) -> bool:
    """Resolve a toctree entry the way Sphinx resolves docnames."""
    target = entry.rsplit("<", 1)[-1].rstrip(">") if "<" in entry else entry
    target = target.strip()
    if not target or "://" in target:
        return True
    base = DOCS if target.startswith("/") else source.parent
    relative = target.lstrip("/")
    return any(
        (base / f"{relative}{suffix}").exists() for suffix in ("", ".rst", ".md")
    )


def test_rst_toctree_targets_exist() -> None:
    """Every toctree entry in docs/*.rst must point at a tracked document."""
    missing: dict[str, list[str]] = {}
    rst_files = sorted(DOCS.rglob("*.rst"))
    assert rst_files
    for path in rst_files:
        unresolved = [
            entry for entry in _toctree_entries(path) if not _target_exists(path, entry)
        ]
        if unresolved:
            missing[str(path.relative_to(ROOT))] = unresolved
    assert missing == {}


def test_issue_67_documents_are_scanned() -> None:
    """The foundations and project-overview toctrees stay covered."""
    scanned = {str(path.relative_to(ROOT)) for path in DOCS.rglob("*.rst")}
    assert "docs/knowledge/foundations/index.rst" in scanned
    assert "docs/reference/project-overview.rst" in scanned
    for relative in (
        "docs/knowledge/foundations/index.rst",
        "docs/reference/project-overview.rst",
    ):
        path = ROOT / relative
        assert all(_target_exists(path, entry) for entry in _toctree_entries(path))
