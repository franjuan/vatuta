"""Tests for `vatuta.policy.trace_views` and the `vatuta policy trace` CLI command."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from typer.testing import CliRunner

from vatuta.client.client import app
from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.trace import write_trace

runner = CliRunner()


def _invoke_trace(args: list[str]) -> Any:
    with patch("vatuta.client.client.setup_logging"):
        return runner.invoke(app, ["policy", "trace", *args])


def _seed_trace(trace_dir: Path, operation: str, invocation_id: str) -> Path:
    ctx = InvocationContext(operation=operation, invocation_id=invocation_id)  # type: ignore[arg-type]
    with ctx.stage("evidence", {"control_id": "ctrl-1"}) as stage:
        stage.output = {"items": [1, 2, 3]}
        stage.llm_calls = [{"call_id": "c1", "prompt": "secret sk-12345678901234567890"}]
    with ctx.stage("criterion", {"control_id": "ctrl-1"}) as stage:
        stage.errors = [{"code": "SYNTHETIC_TEST_FAILED", "message": "boom"}]
    return write_trace(str(trace_dir), ctx)


def test_trace_cli_summary_auto_detects_execution(tmp_path: Path) -> None:
    """Bare invocation ID auto-detects execution traces and returns a compact summary."""
    trace_dir = tmp_path / "traces"
    _seed_trace(trace_dir, "execution", "exec-001")

    res = _invoke_trace(["exec-001", "--trace-dir", str(trace_dir)])

    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["invocation_id"] == "exec-001"
    assert data["operation"] == "execution"
    assert data["stage_count"] == 2
    assert data["total_llm_calls"] == 1
    assert data["error_count"] == 1
    assert "llm_calls" not in data["stages"][0]


def test_trace_cli_stage_and_full_and_uri(tmp_path: Path) -> None:
    """`--stage` filters matching stages, `--full` returns the full trace, and URIs work."""
    trace_dir = tmp_path / "traces"
    _seed_trace(trace_dir, "construction", "const-001")

    stage_res = _invoke_trace(["const-001", "--stage", "evidence", "--trace-dir", str(trace_dir)])
    assert stage_res.exit_code == 0
    stage_data = json.loads(stage_res.stdout)
    assert len(stage_data["stages"]) == 1
    assert stage_data["stages"][0]["name"] == "evidence"
    assert "[REDACTED]" in json.dumps(stage_data["stages"][0]["llm_calls"])

    uri = "vatuta://traces/policy/construction/const-001"
    full_res = _invoke_trace([uri, "--full", "--trace-dir", str(trace_dir)])
    assert full_res.exit_code == 0
    full_data = json.loads(full_res.stdout)
    assert len(full_data["stages"]) == 2


def test_trace_cli_errors_and_no_side_effects(tmp_path: Path) -> None:
    """Missing traces exit 1, invalid/conflicting flags exit 2, and no dirs are created."""
    missing_dir = tmp_path / "does-not-exist"
    missing_res = _invoke_trace(["nope", "--trace-dir", str(missing_dir)])
    assert missing_res.exit_code == 1
    assert not missing_dir.exists()

    bad_id = _invoke_trace(["../secret", "--trace-dir", str(missing_dir)])
    assert bad_id.exit_code == 2

    conflict = _invoke_trace(["x", "--full", "--stage", "evidence", "--trace-dir", str(missing_dir)])
    assert conflict.exit_code == 2
