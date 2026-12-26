"""PolicyConfig tests."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.models.config import ConfigLoader
from src.policy.config import PolicyConfig


def test_defaults() -> None:
    """Defaults match the specification."""
    config = PolicyConfig()
    assert (config.controls_directory, config.trace_directory) == ("data/controls", "logs/policy")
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
