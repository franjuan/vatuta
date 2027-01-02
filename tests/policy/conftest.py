"""Shared fixtures for policy tests."""

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from tests.policy.fake_mcp_server import FIXTURES, FakeMCPServer
from vatuta.mcp.config import MCPContainerConfig
from vatuta.policy.config import PolicyConfig
from vatuta.policy.models.control_definition import ControlDefinition

REPO_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_CONTROL = REPO_ROOT / "specs" / "002-policy-checker" / "contracts" / "reference-control.yaml"


@pytest.fixture
def reference_control_dict() -> dict[str, Any]:
    """Return the reference control as a plain dictionary."""
    return cast(dict[str, Any], yaml.safe_load(REFERENCE_CONTROL.read_text(encoding="utf-8")))


@pytest.fixture
def reference_control(reference_control_dict: dict[str, Any]) -> ControlDefinition:
    """Return the validated reference control."""
    return ControlDefinition.model_validate(reference_control_dict)


@pytest.fixture
def fixture_config() -> dict[str, Any]:
    """Return the raw fixture configuration (`tests/fixtures/policy/vatuta.yaml`)."""
    return cast(dict[str, Any], yaml.safe_load((FIXTURES / "vatuta.yaml").read_text(encoding="utf-8")))


@pytest.fixture
def policy_config(tmp_path: Path, fixture_config: dict[str, Any]) -> PolicyConfig:
    """Return a `PolicyConfig` that points at temporary controls and traces."""
    raw = dict(fixture_config["policy"])
    raw["controls_directory"] = str(tmp_path / "controls")
    raw["trace_directory"] = str(tmp_path / "traces")
    return PolicyConfig.model_validate(raw)


@pytest.fixture
def mcp_servers(fixture_config: dict[str, Any]) -> dict[str, MCPContainerConfig]:
    """Return fixture MCP server configurations keyed by name."""
    return {
        name: MCPContainerConfig.model_validate({"name": name, **raw})
        for name, raw in fixture_config["mcp_servers"].items()
    }


@pytest.fixture(autouse=True)
def reset_fake_mcp() -> None:
    """Forget fake MCP instances between tests."""
    FakeMCPServer.reset()
