"""Tests for `vatuta.policy.sources_catalog`."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vatuta.mcp.config import MCPHttpConfig
from vatuta.policy.config import PolicyConfig
from vatuta.policy.sources_catalog import collect_policy_sources


class _FakeTool:
    def __init__(self, name: str, description: str, schema: dict[str, Any]) -> None:
        self.name = name
        self.description = description
        self.inputSchema = schema


class _FakeMCPClient:
    def __init__(self, _cfg: Any, fail: bool = False) -> None:
        self._fail = fail

    async def __aenter__(self) -> "_FakeMCPClient":
        if self._fail:
            raise RuntimeError("connection refused")
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def list_tools(self) -> Any:
        return SimpleNamespace(
            tools=[_FakeTool("list_prs", "List pull requests", {"type": "object", "properties": {}})]
        )


def test_collect_sources_offline_env_names_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline catalog reports missing env var names without leaking secret values."""
    secret_val = "demo-token-value-12345"  # pragma: allowlist secret
    monkeypatch.setenv("GH_TOKEN_PRESENT", secret_val)
    monkeypatch.delenv("JIRA_TOKEN_MISSING", raising=False)

    policy_cfg = PolicyConfig(evidence_tools={"github": ["list_prs", "forbidden_tool"], "jira": ["search"]})
    servers = {
        "github": MCPHttpConfig(
            name="github",
            url="https://mcp.example.com/github",
            bearer_token_env="GH_TOKEN_PRESENT",
            allowed_tools=["^list_prs$"],
        ),
        "jira": MCPHttpConfig(
            name="jira",
            url="https://mcp.example.com/jira",
            bearer_token_env="JIRA_TOKEN_MISSING",
            allowed_tools=["^search$"],
        ),
    }

    result = asyncio.run(collect_policy_sources(policy_cfg, servers, tmp_path))
    serialized = result.model_dump_json()

    assert secret_val not in serialized
    assert result.total_servers == 2
    assert result.ready_servers == 0

    gh = next(s for s in result.servers if s.server == "github")
    assert gh.missing_env == []
    assert [t.authorized for t in gh.tools] == [True, False]

    jira = next(s for s in result.servers if s.server == "jira")
    assert jira.missing_env == ["JIRA_TOKEN_MISSING"]


def test_collect_sources_probe_enriches_and_reports_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Live probe attaches tool schemas on success and records `EVIDENCE_UNAVAILABLE` on failure."""
    monkeypatch.setenv("GH_TOKEN_OK", "present")
    policy_cfg = PolicyConfig(evidence_tools={"github": ["list_prs"]})
    servers = {
        "github": MCPHttpConfig(
            name="github",
            url="http://127.0.0.1:9001/mcp",
            bearer_token_env="GH_TOKEN_OK",
            allowed_tools=["^list_prs$"],
        )
    }

    ok_res = asyncio.run(
        collect_policy_sources(policy_cfg, servers, tmp_path, probe=True, server_factory=_FakeMCPClient)
    )
    assert ok_res.errors == []
    assert ok_res.servers[0].tools[0].description == "List pull requests"

    fail_res = asyncio.run(
        collect_policy_sources(
            policy_cfg,
            servers,
            tmp_path,
            probe=True,
            server_factory=lambda cfg: _FakeMCPClient(cfg, fail=True),
        )
    )
    assert len(fail_res.errors) == 1
    assert fail_res.errors[0].code == "EVIDENCE_UNAVAILABLE"
    assert fail_res.servers[0].probe_error == "connection refused"
