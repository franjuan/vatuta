"""Trace sanitization, persistence, and reading tests."""

import json
from pathlib import Path

import pytest

from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.models.evidence_declaration import EvidenceDeclaration
from vatuta.policy.pointers import resolve_pointer, validate_pointer
from vatuta.policy.trace import (
    read_trace,
    redact_secrets,
    redact_text,
    sanitize_evidence,
    trace_uri,
    write_trace,
)
from vatuta.policy.trace_resource_error import TraceResourceError

TOKEN = "ghp_" + "a" * 24


def _ctx(op: str = "execution") -> InvocationContext:
    ctx = InvocationContext(operation=op)  # type: ignore[arg-type]
    with ctx.stage("E1", {"token": TOKEN, "note": f"auth Bearer {TOKEN}"}) as stage:
        stage.output = {"password": "p", "ok": 1}
    return ctx


def test_write_and_read_round_trip_with_redaction(tmp_path: Path) -> None:
    """Secrets are redacted on disk and when read."""
    ctx = _ctx()
    path = write_trace(str(tmp_path), ctx)
    assert TOKEN not in path.read_text(encoding="utf-8") and 'password": "p' not in path.read_text(encoding="utf-8")
    trace = read_trace(str(tmp_path), trace_uri("execution", ctx.invocation_id))
    assert trace.invocation_id == ctx.invocation_id and trace.stages[0].name == "E1"


def test_construction_uri_and_distinct_ids(tmp_path: Path) -> None:
    """Construction traces use their own URI; IDs are unique."""
    a, b = _ctx("construction"), _ctx("construction")
    assert a.invocation_id != b.invocation_id
    write_trace(str(tmp_path), a)
    assert read_trace(str(tmp_path), trace_uri("construction", a.invocation_id)).operation == "construction"


@pytest.mark.parametrize(
    "uri",
    [
        "file:///etc/passwd",
        "vatuta://traces/policy/execution/../x",
        "vatuta://traces/policy/execution/..",
        "vatuta://traces/policy/execution/.",
        "vatuta://traces/policy/other/x",
        "vatuta://traces/policy/execution/",
    ],
)
def test_malformed_uri_rejected(tmp_path: Path, uri: str) -> None:
    """Malformed or escaping URIs fail without touching other files."""
    with pytest.raises(TraceResourceError):
        read_trace(str(tmp_path), uri)


def test_missing_and_symlink_escape(tmp_path: Path) -> None:
    """Missing traces and symlinks leaving the directory fail."""
    with pytest.raises(TraceResourceError):
        read_trace(str(tmp_path), trace_uri("execution", "nope"))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "trace.json").write_text(json.dumps({"x": 1}), encoding="utf-8")
    root = tmp_path / "root"
    (root / "execution").mkdir(parents=True)
    (root / "execution" / "evil").symlink_to(outside)
    with pytest.raises(TraceResourceError):
        read_trace(str(root), trace_uri("execution", "evil"))


@pytest.mark.parametrize("identifier", ["..", "../escape", "/absolute", "."])
def test_trace_write_rejects_escaping_identifiers(tmp_path: Path, identifier: str) -> None:
    """Trace writes cannot escape the configured directory through an invocation ID."""
    with pytest.raises(ValueError):
        write_trace(str(tmp_path), InvocationContext(identifier))


def test_trace_write_rejects_external_symlink(tmp_path: Path) -> None:
    """An invocation directory symlink cannot redirect a trace write outside its root."""
    root, outside = tmp_path / "root", tmp_path / "outside"
    (root / "execution").mkdir(parents=True)
    outside.mkdir()
    (root / "execution" / "test-id").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        write_trace(str(root), InvocationContext("test-id"))
    assert not (outside / "trace.json").exists()


def test_trace_retains_redacted_model_samples(tmp_path: Path) -> None:
    """Prompt and response samples survive trace persistence with credentials redacted."""
    ctx = InvocationContext("sample")
    with ctx.stage("criterion") as stage:
        stage.llm_calls.append({"model": "test", "inputs": {"api_key": TOKEN}, "response": {"verdict": True}})
    write_trace(str(tmp_path), ctx)
    trace = read_trace(str(tmp_path), trace_uri("execution", "sample"))
    assert trace.stages[0].llm_calls[0]["inputs"]["api_key"] == "[REDACTED]"
    assert trace.stages[0].llm_calls[0]["response"]["verdict"] is True


def test_traces_are_never_age_deleted(tmp_path: Path) -> None:
    """Old trace files stay in place."""
    ctx = _ctx()
    path = write_trace(str(tmp_path), ctx)
    import os

    os.utime(path, (1, 1))
    write_trace(str(tmp_path), _ctx())
    assert path.exists()


def test_write_failure_raises(tmp_path: Path) -> None:
    """An unwritable directory raises OSError."""
    blocked = tmp_path / "file"
    blocked.write_text("x", encoding="utf-8")
    with pytest.raises(OSError):
        write_trace(str(blocked / "sub"), _ctx())


def _declaration(safe: list[str], redact: list[str]) -> EvidenceDeclaration:
    return EvidenceDeclaration(
        name="sample",
        server="reference",
        tool="reference_prs",
        complete_when="true",
        trace_safe_text_paths=safe,
        trace_redact_paths=redact,
    )


def test_control_paths_redact_wins_and_missing_targets_ignored() -> None:
    """Safe text first, redact second; parent subtree wins; absent targets have no effect."""
    payload = {"items": [{"title": "t", "body": "b", "k": 2}], "a/b": {"~": "s"}}
    out = sanitize_evidence(
        payload, _declaration(["/items/0/title", "/items/0/body", "/a~1b/~0"], ["/items/0/body", "/nope/1"])
    )
    assert out["items"][0] == {"title": "t", "body": "[REDACTED]", "k": 2}
    assert out["a/b"]["~"] == "s"
    out = sanitize_evidence(payload, _declaration(["/items/0/title"], ["/items/0"]))
    assert out["items"][0] == "[REDACTED]"


def test_unlisted_text_masked_and_credentials_always_redacted() -> None:
    """Unlisted strings are masked; credentials are redacted even in safe paths."""
    out = sanitize_evidence({"t": f"x {TOKEN}", "u": "plain"}, _declaration(["/t"], []))
    assert TOKEN not in json.dumps(out) and out["u"] == "[TEXT_REDACTED]"


@pytest.mark.parametrize("use_declaration", [False, True])
def test_trace_preserves_text_by_default(use_declaration: bool) -> None:
    """Omitted or empty path lists preserve text while credentials stay redacted."""
    declaration = _declaration([], []) if use_declaration else None
    payload = {"text": "plain", "password": "private"}  # pragma: allowlist secret
    assert sanitize_evidence(payload, declaration) == {"text": "plain", "password": "[REDACTED]"}


def test_redact_helpers_and_pointers() -> None:
    """Helpers cover keys, text and pointer semantics."""
    assert redact_secrets({"api_key": "x", "n": [f"t {TOKEN}"]}) == {"api_key": "[REDACTED]", "n": ["t [REDACTED]"]}
    assert "[REDACTED]" in redact_text("password=hunter2")
    assert resolve_pointer({"a": [None]}, "/a/0") == (True, None)
    assert resolve_pointer({"a": []}, "/a/0") == (False, None)
    assert resolve_pointer({"*": 1}, "/*") == (True, 1)
    with pytest.raises(ValueError):
        validate_pointer("x")


def test_redact_secrets_preserves_token_usage_metrics() -> None:
    """Numeric LLM token-usage counters are preserved while credential tokens stay redacted."""
    sample = {
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 45,
            "total_tokens": 165,
            "prompt_tokens_details": {"cached_tokens": 10},
        },
        "access_token": "secret-val",
    }
    assert redact_secrets(sample) == {
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 45,
            "total_tokens": 165,
            "prompt_tokens_details": {"cached_tokens": 10},
        },
        "access_token": "[REDACTED]",
    }
