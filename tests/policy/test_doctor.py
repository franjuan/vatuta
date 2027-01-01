"""Tests for `vatuta.policy.doctor`."""

import asyncio
from pathlib import Path

import pytest

from vatuta.mcp.config import MCPHttpConfig
from vatuta.models.config import LLMBackendConfig, VatutaConfig
from vatuta.policy.config import PolicyConfig
from vatuta.policy.doctor import run_policy_doctor


def test_doctor_zero_config_is_degraded_and_side_effect_free(tmp_path: Path) -> None:
    """Zero-config doctor warns without errors and creates no missing directories."""
    controls_dir = tmp_path / "missing_controls"
    trace_dir = tmp_path / "missing_traces"

    result = asyncio.run(run_policy_doctor(VatutaConfig(), controls_dir, trace_dir))

    assert result.status == "degraded"
    assert result.errors == []
    assert not controls_dir.exists()
    assert not trace_dir.exists()


def test_doctor_reports_missing_mcp_env_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Doctor returns status `error` with remediation when a required MCP env var is unset."""
    monkeypatch.delenv("DEMO_HTTP_TOKEN", raising=False)
    cfg = VatutaConfig(
        policy=PolicyConfig(evidence_tools={"github": ["list_prs"]}),
        mcp_servers={
            "github": MCPHttpConfig(
                name="github",
                url="http://127.0.0.1:8080/mcp",
                bearer_token_env="DEMO_HTTP_TOKEN",
                allowed_tools=["^list_prs$"],
            )
        },
    )

    result = asyncio.run(run_policy_doctor(cfg, tmp_path / "c", tmp_path / "t"))

    assert result.status == "error"
    mcp_check = next(item for item in result.checks if item.id == "mcp_github")
    assert mcp_check.status == "error"
    assert "DEMO_HTTP_TOKEN" in (mcp_check.remediation or "")


def test_doctor_warns_on_permissive_secrets_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Doctor warns when `secrets.env` has group/world-readable POSIX permissions."""
    secrets = tmp_path / "secrets.env"
    secrets.write_text("SAMPLE_VAR=1\n", encoding="utf-8")
    secrets.chmod(0o644)
    monkeypatch.setenv("VATUTA_SECRETS_FILE", str(secrets))

    result = asyncio.run(run_policy_doctor(VatutaConfig(), tmp_path / "c", tmp_path / "t"))

    sec_check = next(item for item in result.checks if item.id == "secrets_permissions")
    assert sec_check.status == "warning"
    assert "chmod 600" in (sec_check.remediation or "")


def test_doctor_validates_top_level_llm_backends_without_rag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Doctor validates policy roles against top-level `llm_backends` when `rag` is omitted."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    cfg = VatutaConfig(
        llm_backends={"gemini_pro": LLMBackendConfig(model="gemini/gemini-3.1-pro-preview")},
        policy=PolicyConfig(creation_backend="gemini_pro", evaluation_backend="gemini_pro"),
    )

    result = asyncio.run(run_policy_doctor(cfg, tmp_path / "c", tmp_path / "t"))

    assert next(item for item in result.checks if item.id == "llm_creation").status == "ok"
    assert next(item for item in result.checks if item.id == "llm_evaluation").status == "ok"
