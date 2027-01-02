"""Unit tests for CLI client pre-flight checks and error handling."""

from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from vatuta.client.client import app
from vatuta.llm.errors import (
    LLMAuthenticationError,
    LLMRateLimitError,
)
from vatuta.models.config import LLMBackendConfig, RagConfig, VatutaConfig


def _create_mock_config(model: str = "google/gemini-2.5-flash") -> VatutaConfig:
    """Create a minimal VatutaConfig instance for CLI tests.

    Args:
        model: Model identifier string.

    Returns:
        Configured VatutaConfig mock instance.
    """
    mock_cfg = MagicMock(spec=VatutaConfig)
    rag_conf = MagicMock(spec=RagConfig)
    backend_conf = MagicMock(spec=LLMBackendConfig)
    backend_conf.model = model
    backend_conf.temperature = 0.7
    backend_conf.max_tokens = 1000
    backend_conf.extra_kwargs = {}

    rag_conf.llm_backends = {"gemini": backend_conf}
    rag_conf.router_backend = "gemini"
    rag_conf.generator_backend = "gemini"

    mock_cfg.rag = rag_conf
    mock_cfg.entities_manager = MagicMock()
    mock_cfg.entities_manager.storage_path = "data/entities.json"
    mock_cfg.qdrant = MagicMock()
    mock_cfg.qdrant.embeddings.model = "sentence-transformers/all-MiniLM-L6-v2"
    return mock_cfg


def test_cli_preflight_missing_credentials_fails_cleanly() -> None:
    """Test startup pre-flight check terminates with exit code 1 on missing credentials."""
    runner = CliRunner()
    mock_cfg = _create_mock_config()

    with patch("vatuta.client.client.ConfigLoader.load", return_value=mock_cfg):
        with patch("vatuta.client.client.QdrantDocumentManager"):
            with patch(
                "vatuta.llm.provider.litellm.validate_environment",
                return_value={
                    "keys_in_environment": False,
                    "missing_keys": ["GEMINI_API_KEY"],
                },
            ):
                result = runner.invoke(app, ["ask", "What is Vatuta?"])

                assert result.exit_code == 1
                assert "Missing required environment credentials" in result.output
                assert "Traceback (most recent call last)" not in result.output


def test_cli_preflight_malformed_model_fails_cleanly() -> None:
    """Test startup pre-flight check terminates with exit code 1 on malformed model ID."""
    runner = CliRunner()
    mock_cfg = _create_mock_config(model="invalid-model-without-slash")

    with patch("vatuta.client.client.ConfigLoader.load", return_value=mock_cfg):
        with patch("vatuta.client.client.QdrantDocumentManager"):
            result = runner.invoke(app, ["ask", "What is Vatuta?"])

            assert result.exit_code == 1
            assert "provider/model" in result.output
            assert "Traceback (most recent call last)" not in result.output


def test_cli_runtime_ratelimit_error_fails_cleanly() -> None:
    """Test runtime LLMRateLimitError terminates with exit code 1 and clean output."""
    runner = CliRunner()
    mock_cfg = _create_mock_config()

    with patch("vatuta.client.client.ConfigLoader.load", return_value=mock_cfg):
        with patch("vatuta.llm.provider.LLMProviderManager.validate_backends"):
            with patch("vatuta.client.client.QdrantDocumentManager"):
                with patch("vatuta.client.client._get_enabled_sources", return_value=[]):
                    with patch("vatuta.client.client.RAGAgent") as mock_agent_cls:
                        mock_instance = MagicMock()
                        mock_instance.run.side_effect = LLMRateLimitError("Rate limit exceeded. Quota exhausted.")
                        mock_agent_cls.return_value = mock_instance

                        result = runner.invoke(app, ["ask", "What is Vatuta?"])

                        assert result.exit_code == 1
                        assert "Rate limit exceeded" in result.output
                        assert "LLM Runtime Error" in result.output
                        assert "Traceback (most recent call last)" not in result.output


def test_cli_runtime_auth_error_fails_cleanly() -> None:
    """Test runtime LLMAuthenticationError terminates with exit code 1 and clean output."""
    runner = CliRunner()
    mock_cfg = _create_mock_config()

    with patch("vatuta.client.client.ConfigLoader.load", return_value=mock_cfg):
        with patch("vatuta.llm.provider.LLMProviderManager.validate_backends"):
            with patch("vatuta.client.client.QdrantDocumentManager"):
                with patch("vatuta.client.client._get_enabled_sources", return_value=[]):
                    with patch("vatuta.client.client.RAGAgent") as mock_agent_cls:
                        mock_instance = MagicMock()
                        mock_instance.run.side_effect = LLMAuthenticationError(
                            "Authentication failed: Invalid API Key."
                        )
                        mock_agent_cls.return_value = mock_instance

                        result = runner.invoke(app, ["ask", "What is Vatuta?"])

                        assert result.exit_code == 1
                        assert "Authentication failed" in result.output
                        assert "LLM Runtime Error" in result.output
                        assert "Traceback (most recent call last)" not in result.output


def test_cli_ask_success() -> None:
    """Test successful CLI ask execution terminates with exit code 0."""
    runner = CliRunner()
    mock_cfg = _create_mock_config()

    with patch("vatuta.client.client.ConfigLoader.load", return_value=mock_cfg):
        with patch("vatuta.llm.provider.LLMProviderManager.validate_backends"):
            with patch("vatuta.client.client.QdrantDocumentManager"):
                with patch("vatuta.client.client._get_enabled_sources", return_value=[]):
                    with patch("vatuta.client.client.RAGAgent") as mock_agent_cls:
                        mock_instance = MagicMock()
                        mock_instance.run.return_value = {
                            "answer": "Vatuta is a Personal AI Assistant.",
                            "router_cot": {},
                            "generator_cot": "",
                            "routing_summary": "",
                        }
                        mock_agent_cls.return_value = mock_instance

                        result = runner.invoke(app, ["ask", "What is Vatuta?"])

                        assert result.exit_code == 0
                        assert "Vatuta is a Personal AI Assistant." in result.output


def test_cli_ask_missing_rag_extras_shows_friendly_error() -> None:
    """Running a RAG command without [rag] installed shows a clear install hint."""
    runner = CliRunner()
    mock_cfg = _create_mock_config()

    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=mock_cfg),
        patch("vatuta.llm.provider.LLMProviderManager.validate_backends"),
        patch(
            "vatuta.client.client._create_qdrant_manager",
            side_effect=lambda _cfg: __import__(
                "vatuta.client.client", fromlist=["_missing_rag_extras_exit"]
            )._missing_rag_extras_exit(ImportError("No module named 'qdrant_client'")),
        ),
    ):
        result = runner.invoke(app, ["ask", "What is Vatuta?"])
        assert result.exit_code == 1
        assert "vatuta[rag]" in result.output


def test_cli_ask_missing_qdrant_section_fails_cleanly() -> None:
    """Running a RAG command without a qdrant config section fails cleanly."""
    runner = CliRunner()
    mock_cfg = _create_mock_config()
    mock_cfg.qdrant = None

    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=mock_cfg),
        patch("vatuta.llm.provider.LLMProviderManager.validate_backends"),
    ):
        result = runner.invoke(app, ["ask", "What is Vatuta?"])
        assert result.exit_code == 1
        assert "Missing 'qdrant' section" in result.output


def test_policy_command_does_not_create_data_dir_or_import_rag(tmp_path: object) -> None:
    """Policy commands avoid creating CWD data/ and lightweight config import avoids RAG libraries."""
    import subprocess
    import sys
    from pathlib import Path

    assert isinstance(tmp_path, Path)
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import vatuta.client.client; import vatuta.models.config; "
                "heavy = [m for m in ('sentence_transformers','langchain','qdrant_client','spacy','jira','slack_sdk') "
                "if m in sys.modules]; assert not heavy, heavy"
            ),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert not (tmp_path / "data").exists()
