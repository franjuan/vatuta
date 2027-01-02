"""Tests for XDG, strict-workspace, and legacy path resolution."""

import os
from pathlib import Path

import pytest

from vatuta.utils.paths import (
    load_secrets_env,
    resolve_config_path,
    resolve_controls_directory,
    resolve_log_config_path,
    resolve_trace_directory,
)


def test_config_path_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Config resolution respects explicit > VATUTA_CONFIG > VATUTA_HOME > legacy > XDG."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-cfg"))
    monkeypatch.delenv("VATUTA_CONFIG", raising=False)
    monkeypatch.delenv("VATUTA_HOME", raising=False)

    path, explicit = resolve_config_path()
    assert path == tmp_path / "xdg-cfg" / "vatuta" / "config.yaml" and explicit is False

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "vatuta.yaml").write_text("policy: {}\n", encoding="utf-8")
    path, explicit = resolve_config_path()
    assert path == Path("config/vatuta.yaml") and explicit is False

    monkeypatch.setenv("VATUTA_HOME", str(tmp_path / "home"))
    path, explicit = resolve_config_path()
    assert path == tmp_path / "home" / "config.yaml" and explicit is False

    monkeypatch.setenv("VATUTA_CONFIG", str(tmp_path / "env.yaml"))
    path, explicit = resolve_config_path()
    assert path == tmp_path / "env.yaml" and explicit is True

    path, explicit = resolve_config_path(str(tmp_path / "cli.yaml"))
    assert path == tmp_path / "cli.yaml" and explicit is True


def test_controls_and_trace_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Controls and traces follow CLI > env > VATUTA_HOME > .vatuta > config > legacy > XDG."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    for key in ("VATUTA_CONTROLS_DIR", "VATUTA_TRACE_DIR", "VATUTA_HOME"):
        monkeypatch.delenv(key, raising=False)

    assert resolve_controls_directory() == tmp_path / "xdg-data" / "vatuta" / "controls"
    assert resolve_trace_directory() == tmp_path / "xdg-state" / "vatuta" / "traces"

    (tmp_path / "data" / "controls").mkdir(parents=True)
    (tmp_path / "logs" / "policy").mkdir(parents=True)
    assert resolve_controls_directory() == Path("data/controls")
    assert resolve_trace_directory() == Path("logs/policy")

    assert resolve_controls_directory(configured="/opt/controls") == Path("/opt/controls")
    assert resolve_trace_directory(configured="/opt/traces") == Path("/opt/traces")

    (tmp_path / ".vatuta").mkdir()
    assert resolve_controls_directory(configured="/opt/controls") == Path(".vatuta/controls")
    assert resolve_trace_directory(configured="/opt/traces") == Path(".vatuta/traces")

    monkeypatch.setenv("VATUTA_HOME", str(tmp_path / "vhome"))
    assert resolve_controls_directory() == tmp_path / "vhome" / "controls"
    assert resolve_trace_directory() == tmp_path / "vhome" / "traces"

    monkeypatch.setenv("VATUTA_CONTROLS_DIR", str(tmp_path / "env-c"))
    monkeypatch.setenv("VATUTA_TRACE_DIR", str(tmp_path / "env-t"))
    assert resolve_controls_directory() == tmp_path / "env-c"
    assert resolve_trace_directory() == tmp_path / "env-t"

    assert resolve_controls_directory(explicit=tmp_path / "cli-c") == tmp_path / "cli-c"
    assert resolve_trace_directory(explicit=tmp_path / "cli-t") == tmp_path / "cli-t"


def test_workspace_override_rejects_privileged_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Workspace .vatuta/config.yaml cannot define mcp_servers or escape the workspace."""
    monkeypatch.chdir(tmp_path)
    for key in ("VATUTA_CONTROLS_DIR", "VATUTA_TRACE_DIR", "VATUTA_HOME"):
        monkeypatch.delenv(key, raising=False)
    ws = tmp_path / ".vatuta"
    ws.mkdir()
    (ws / "config.yaml").write_text("controls_directory: custom-controls\n", encoding="utf-8")
    assert resolve_controls_directory() == Path(".vatuta/custom-controls")

    (ws / "config.yaml").write_text("mcp_servers:\n  evil:\n    image: alpine\n", encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden"):
        resolve_controls_directory()

    (ws / "config.yaml").write_text("controls_directory: ../../outside\n", encoding="utf-8")
    with pytest.raises(ValueError, match="within the workspace root"):
        resolve_controls_directory()


def test_log_config_and_secrets_env_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Log config falls back to XDG and secrets.env populates only missing env vars."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("VATUTA_SECRETS_FILE", raising=False)
    monkeypatch.delenv("VATUTA_HOME", raising=False)
    monkeypatch.delenv("TEST_VATUTA_VAR", raising=False)
    monkeypatch.setenv("EXISTING_KEY", "from-shell")

    assert resolve_log_config_path() is None
    xdg_dir = tmp_path / "xdg" / "vatuta"
    xdg_dir.mkdir(parents=True)
    (xdg_dir / "logging.yaml").write_text("version: 1\n", encoding="utf-8")
    assert resolve_log_config_path() == xdg_dir / "logging.yaml"

    secrets = xdg_dir / "secrets.env"
    secrets.write_text(
        '# comment\nexport TEST_VATUTA_VAR="abc123"\nEXISTING_KEY=from-file\n',
        encoding="utf-8",
    )
    os.chmod(secrets, 0o600)
    loaded = load_secrets_env()
    assert loaded == secrets
    assert os.environ["TEST_VATUTA_VAR"] == "abc123"
    assert os.environ["EXISTING_KEY"] == "from-shell"
