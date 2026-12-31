"""Regression tests for the CI lane and advisory audit configuration."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    # PyYAML parses the YAML 1.1 key ``on`` as the boolean True.
    return workflow.get("on", workflow.get(True))


def _steps(workflow: dict, job: str) -> list[dict]:
    return workflow["jobs"][job]["steps"]


def test_ci_has_schedule_pr_concurrency_and_job_timeouts() -> None:
    ci = _load("ci.yml")
    triggers = _triggers(ci)
    assert {"push", "pull_request", "schedule", "workflow_dispatch"} <= set(triggers)
    assert triggers["schedule"][0]["cron"]
    assert ci["concurrency"]["cancel-in-progress"]
    for name, job in ci["jobs"].items():
        assert isinstance(job.get("timeout-minutes"), int), name
        assert job["timeout-minutes"] > 0


def test_every_setup_uv_step_caches_the_lockfile() -> None:
    for name in ("ci.yml",):
        workflow = _load(name)
        uv_steps = [
            step
            for job in workflow["jobs"].values()
            for step in job["steps"]
            if str(step.get("uses", "")).startswith("astral-sh/setup-uv@")
        ]
        assert uv_steps
        for step in uv_steps:
            assert step["with"]["enable-cache"] is True
            assert step["with"]["cache-dependency-glob"] == "uv.lock"


def test_pull_requests_use_single_python_lane_while_schedule_runs_matrix() -> None:
    ci = _load("ci.yml")
    test_strategy = ci["jobs"]["test"]["strategy"]["matrix"]["python-version"]
    assert "pull_request" in test_strategy
    assert test_strategy.startswith("${{ fromJSON(")
    assert "'[\"3.11\"]'" in test_strategy
    assert '\'["3.11", "3.12"]\'' in test_strategy


def test_security_job_is_blocking_and_audit_is_scheduled_advisory() -> None:
    ci = _load("ci.yml")
    security = ci["jobs"]["security"]
    assert "timeout-minutes" in security
    security_commands = "\n".join(
        str(step.get("run", "")) for step in security["steps"]
    )
    assert "pytest tests/security/" in security_commands
    assert "pip-audit" not in security_commands
    assert "continue-on-error" not in security

    audit = ci["jobs"]["dependency-audit"]
    assert audit["continue-on-error"] is True
    assert "schedule" in audit["if"]
    assert "workflow_dispatch" in audit["if"]
    audit_commands = "\n".join(str(step.get("run", "")) for step in audit["steps"])
    assert "pip-audit" in audit_commands
    assert "uv export --locked" in audit_commands


def test_manuscript_validation_cancels_superseded_runs() -> None:
    workflow = _load("manuscript-validation.yml")
    assert workflow["concurrency"]["cancel-in-progress"]
    assert workflow["jobs"]["manuscript"]["timeout-minutes"] > 0
