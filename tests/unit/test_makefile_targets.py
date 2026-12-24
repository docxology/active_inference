"""Regression tests for audit issue #38: Makefile entry points must resolve."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAKEFILE = ROOT / "Makefile"


def test_makefile_uses_uv_not_retired_venv() -> None:
    assert "venv/bin/activate" not in MAKEFILE.read_text()


def test_makefile_python_paths_exist() -> None:
    text = MAKEFILE.read_text()
    missing = [
        match.group(1)
        for match in re.finditer(r"python\s+([^\s#]+\.py)\b", text)
        if not (ROOT / match.group(1)).exists()
    ]
    assert missing == []


def test_makefile_does_not_advertise_removed_targets() -> None:
    text = MAKEFILE.read_text()
    for target in (
        "learn-research",
        "learn-applications",
        "run-experiments",
        "run-simulations",
        "visualize-concepts",
        "monitor",
    ):
        assert target not in text
