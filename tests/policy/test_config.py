"""PolicyConfig tests."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from vatuta.models.config import ConfigLoader
from vatuta.policy.config import PolicyConfig


def test_defaults() -> None:
    """Defaults defer path resolution to workspace/XDG resolvers."""
    config = PolicyConfig()
    assert (config.controls_directory, config.trace_directory) == (None, None)
    assert (config.trial_attempts, config.discovery_max_queries, config.discovery_max_output_bytes) == (1, 5, 4096)
    assert (config.check_max_filter_queries, config.check_max_output_bytes) == (3, 4096)
    assert config.evidence_tools == {}


@pytest.mark.parametrize(
    "field,value",
    [
        ("trial_attempts", -1),
        ("discovery_max_queries", -1),
        ("discovery_max_output_bytes", 0),
        ("check_max_filter_queries", 0),
        ("check_max_output_bytes", 0),
    ],
)
def test_invalid_limits(field: str, value: int) -> None:
    """Invalid limits fail."""
    with pytest.raises(ValidationError):
        PolicyConfig.model_validate({field: value})


def test_invalid_tool_catalog() -> None:
    """Each server maps to a list of tool names."""
    with pytest.raises(ValidationError):
        PolicyConfig.model_validate({"evidence_tools": {"reference": "reference_prs"}})


def test_fixture_and_pre_feature_config_load(tmp_path: Path) -> None:
    """Fixture config loads and a config without `policy` still loads."""
    loaded = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    assert loaded.policy.evidence_tools == {"reference": ["reference_prs", "reference_issues"]}
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text(
        "rag:\n  llm_backends:\n    g: {model: gemini/x}\n  router_backend: g\n  generator_backend: g\n"
        "qdrant: {embeddings_model: a, sparse_embeddings_model: b}\nsources: {}\n",
        encoding="utf-8",
    )
    assert ConfigLoader.load(str(legacy)).policy == PolicyConfig()


def test_policy_only_config_loads_without_qdrant_sources_or_rag(tmp_path: Path) -> None:
    """Policy-only configurations use top-level llm_backends without requiring qdrant, sources, or rag."""
    minimal = tmp_path / "policy-only.yaml"
    minimal.write_text(
        "llm_backends:\n  gemini_pro: {model: gemini/gemini-3.1-pro-preview}\n"
        "policy:\n  controls_directory: /tmp/controls\n",
        encoding="utf-8",
    )
    loaded = ConfigLoader.load(str(minimal))
    assert loaded.qdrant is None
    assert loaded.rag is None
    assert set(loaded.llm_backends) == {"gemini_pro"}
    assert loaded.resolve_policy_backend("creation") == "gemini_pro"
    assert loaded.sources.slack == {}
    assert loaded.policy.controls_directory == "/tmp/controls"
