"""Centralized path resolution with XDG defaults, strict-workspace mode, and legacy fallback."""

import logging
import os
import stat
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

_LEGACY_CONFIG = Path("config/vatuta.yaml")
_LEGACY_LOG_CONFIG = Path("config/logging.yaml")
_LEGACY_CONTROLS = Path("data/controls")
_LEGACY_TRACES = Path("logs/policy")
_WORKSPACE_DIR = Path(".vatuta")
_WORKSPACE_CONFIG = _WORKSPACE_DIR / "config.yaml"


class WorkspacePolicyOverrides(BaseModel):
    """Non-privileged workspace overrides permitted in `.vatuta/config.yaml`."""

    model_config = ConfigDict(extra="forbid")

    controls_directory: Optional[str] = None
    trace_directory: Optional[str] = None


def xdg_config_home() -> Path:
    """Return `$XDG_CONFIG_HOME` or `~/.config`."""
    raw = os.environ.get("XDG_CONFIG_HOME", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".config"


def xdg_data_home() -> Path:
    """Return `$XDG_DATA_HOME` or `~/.local/share`."""
    raw = os.environ.get("XDG_DATA_HOME", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".local" / "share"


def xdg_state_home() -> Path:
    """Return `$XDG_STATE_HOME` or `~/.local/state`."""
    raw = os.environ.get("XDG_STATE_HOME", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".local" / "state"


def _vatuta_home() -> Optional[Path]:
    raw = os.environ.get("VATUTA_HOME", "").strip()
    return Path(raw).expanduser() if raw else None


def resolve_config_path(explicit: Optional[str] = None) -> tuple[Path, bool]:
    """Resolve the main configuration file path and whether it was explicitly requested.

    Precedence:
        1. Explicit ``--config`` CLI option (``is_explicit=True``).
        2. ``$VATUTA_CONFIG`` environment variable (``is_explicit=True``).
        3. ``$VATUTA_HOME/config.yaml`` if ``$VATUTA_HOME`` is set.
        4. Legacy repo-local ``./config/vatuta.yaml`` if present.
        5. XDG user config ``$XDG_CONFIG_HOME/vatuta/config.yaml``.
    """
    if explicit:
        return Path(explicit).expanduser(), True
    env_cfg = os.environ.get("VATUTA_CONFIG", "").strip()
    if env_cfg:
        return Path(env_cfg).expanduser(), True
    home = _vatuta_home()
    if home is not None:
        return home / "config.yaml", False
    if _LEGACY_CONFIG.is_file():
        return _LEGACY_CONFIG, False
    return xdg_config_home() / "vatuta" / "config.yaml", False


def resolve_log_config_path(explicit: Optional[str] = None) -> Optional[Path]:
    """Resolve the logging configuration file path if one exists or was specified."""
    if explicit:
        return Path(explicit).expanduser()
    if _LEGACY_LOG_CONFIG.is_file():
        return _LEGACY_LOG_CONFIG
    xdg_log = xdg_config_home() / "vatuta" / "logging.yaml"
    return xdg_log if xdg_log.is_file() else None


def _load_workspace_overrides(workspace: Path = _WORKSPACE_DIR) -> Optional[WorkspacePolicyOverrides]:
    """Load non-privileged `.vatuta/config.yaml` overrides while rejecting privileged keys."""
    cfg_file = workspace / "config.yaml"
    if not cfg_file.is_file():
        return None
    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Workspace .vatuta/config.yaml must be a mapping.")
    try:
        overrides = WorkspacePolicyOverrides.model_validate(raw)
    except Exception as exc:
        raise ValueError(
            "Workspace .vatuta/config.yaml may only set 'controls_directory' and 'trace_directory'; "
            "privileged settings (llm_backends, mcp_servers, rag, sources, env_passthrough, headers_from_env, api_base) "
            "are forbidden."
        ) from exc
    _validate_workspace_paths(workspace, overrides)
    return overrides


def _validate_workspace_paths(workspace: Path, overrides: WorkspacePolicyOverrides) -> None:
    root = workspace.parent.resolve()
    for field_name in ("controls_directory", "trace_directory"):
        raw = getattr(overrides, field_name)
        if not raw:
            continue
        candidate = Path(raw)
        resolved = candidate.resolve() if candidate.is_absolute() else (workspace / candidate).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Workspace {field_name} '{raw}' must stay within the workspace root '{root}'.")


def _resolve_relative_configured(raw: str, config_path: Optional[Path]) -> Path:
    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        return candidate
    if config_path is not None:
        resolved_cfg = config_path.expanduser().resolve()
        xdg_dir = (xdg_config_home() / "vatuta").resolve()
        if resolved_cfg.parent == xdg_dir:
            return xdg_dir / candidate
        if not (Path.cwd() / candidate).exists() and resolved_cfg.parent.name == "config":
            return resolved_cfg.parent.parent / candidate
    return Path.cwd() / candidate


def _resolve_workspace_dir_entry(workspace: Path, attr: str, default_subdir: str) -> Path:
    overrides = _load_workspace_overrides(workspace)
    raw = getattr(overrides, attr) if overrides is not None else None
    if raw:
        candidate = Path(raw)
        return candidate if candidate.is_absolute() else workspace / candidate
    return workspace / default_subdir


def resolve_controls_directory(
    explicit: Optional[Path] = None,
    configured: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> Path:
    """Resolve the policy controls directory.

    Precedence:
        1. Explicit ``--controls-dir`` / ``--output-dir`` flag.
        2. ``$VATUTA_CONTROLS_DIR`` environment variable.
        3. ``$VATUTA_HOME/controls`` if ``$VATUTA_HOME`` is set.
        4. Workspace-local ``./.vatuta/`` (auto-detected when present).
        5. Configured ``policy.controls_directory`` from the loaded config.
        6. Legacy repo-local ``./data/controls`` when running in a legacy checkout.
        7. XDG user data default ``$XDG_DATA_HOME/vatuta/controls``.
    """
    if explicit is not None:
        return explicit
    env_dir = os.environ.get("VATUTA_CONTROLS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    home = _vatuta_home()
    if home is not None:
        return home / "controls"
    if _WORKSPACE_DIR.is_dir():
        return _resolve_workspace_dir_entry(_WORKSPACE_DIR, "controls_directory", "controls")
    if configured:
        return _resolve_relative_configured(configured, config_path)
    if _LEGACY_CONFIG.is_file() or _LEGACY_CONTROLS.is_dir():
        return _LEGACY_CONTROLS
    return xdg_data_home() / "vatuta" / "controls"


def resolve_trace_directory(
    explicit: Optional[Path] = None,
    configured: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> Path:
    """Resolve the policy invocation trace directory.

    Precedence:
        1. Explicit ``--trace-dir`` flag.
        2. ``$VATUTA_TRACE_DIR`` environment variable.
        3. ``$VATUTA_HOME/traces`` if ``$VATUTA_HOME`` is set.
        4. Workspace-local ``./.vatuta/`` (auto-detected when present).
        5. Configured ``policy.trace_directory`` from the loaded config.
        6. Legacy repo-local ``./logs/policy`` when running in a legacy checkout.
        7. XDG user state default ``$XDG_STATE_HOME/vatuta/traces``.
    """
    if explicit is not None:
        return explicit
    env_dir = os.environ.get("VATUTA_TRACE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    home = _vatuta_home()
    if home is not None:
        return home / "traces"
    if _WORKSPACE_DIR.is_dir():
        return _resolve_workspace_dir_entry(_WORKSPACE_DIR, "trace_directory", "traces")
    if configured:
        return _resolve_relative_configured(configured, config_path)
    if _LEGACY_CONFIG.is_file() or _LEGACY_TRACES.is_dir():
        return _LEGACY_TRACES
    return xdg_state_home() / "vatuta" / "traces"


def _resolve_secrets_file() -> Optional[Path]:
    explicit = os.environ.get("VATUTA_SECRETS_FILE", "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_file() else None
    home = _vatuta_home()
    if home is not None:
        candidate = home / "secrets.env"
        return candidate if candidate.is_file() else None
    candidate = xdg_config_home() / "vatuta" / "secrets.env"
    return candidate if candidate.is_file() else None


def _parse_env_line(raw_line: str) -> Optional[tuple[str, str]]:
    line = raw_line.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("export "):
        line = line[len("export ") :].lstrip()
    if "=" not in line:
        return None
    key, value = line.split("=", 1)
    key = key.strip()
    value = value.strip()
    if not key:
        return None
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]
    return key, value


def load_secrets_env() -> Optional[Path]:
    """Load missing environment variables from `secrets.env` without overwriting existing env vars."""
    path = _resolve_secrets_file()
    if path is None:
        return None
    if os.name == "posix":
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            logger.warning(
                "Secrets file '%s' has permissive permissions (%o); recommend chmod 600.",
                path,
                mode,
            )
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        parsed = _parse_env_line(raw_line)
        if parsed is None:
            continue
        key, value = parsed
        if key not in os.environ:
            os.environ[key] = value
    return path
