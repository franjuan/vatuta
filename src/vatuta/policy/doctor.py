"""Pre-flight offline and optional live health diagnostics for Vatuta policy operations."""

import logging
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Optional

from vatuta.llm.errors import LLMConfigurationError
from vatuta.llm.provider import LLMProviderManager
from vatuta.mcp.config import MCPContainerConfig, MCPServerConfig
from vatuta.models.config import VatutaConfig
from vatuta.policy.models.doctor_check_item import DoctorCheckItem
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_doctor_result import PolicyDoctorResult
from vatuta.policy.sources_catalog import collect_policy_sources
from vatuta.policy.trace import redact_text
from vatuta.utils.paths import _load_workspace_overrides, _resolve_secrets_file

logger = logging.getLogger(__name__)


def _check_directory_rw(check_id: str, label: str, path: Path) -> DoctorCheckItem:
    """Check read/write accessibility without creating directories (side-effect-free)."""
    target = path
    exists = target.exists()
    probe = target
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    readable = os.access(probe, os.R_OK)
    writable = os.access(probe, os.W_OK)
    if readable and writable:
        detail = "exists and is R/W" if exists else f"will be created under writable parent '{probe}'"
        return DoctorCheckItem(id=check_id, category="storage", status="ok", message=f"{label} '{path}' {detail}.")
    return DoctorCheckItem(
        id=check_id,
        category="storage",
        status="error",
        message=f"{label} '{path}' is not read/writable (checked '{probe}').",
        remediation=f"Grant R/W permissions on '{probe}' or override {label} with a writable path.",
    )


def _check_config_and_secrets(config_path: Optional[Path]) -> list[DoctorCheckItem]:
    items: list[DoctorCheckItem] = []
    if config_path is not None and config_path.is_file():
        items.append(
            DoctorCheckItem(
                id="config_file",
                category="config",
                status="ok",
                message=f"Loaded configuration from '{config_path}'.",
            )
        )
    else:
        items.append(
            DoctorCheckItem(
                id="config_file",
                category="config",
                status="warning",
                message="No configuration file found; using zero-config defaults.",
                remediation="Create ~/.config/vatuta/config.yaml or pass --config <path> to enable LLM and MCP.",
            )
        )
    if Path(".vatuta/config.yaml").is_file():
        try:
            _load_workspace_overrides()
            items.append(
                DoctorCheckItem(
                    id="workspace_overrides",
                    category="config",
                    status="ok",
                    message="Workspace '.vatuta/config.yaml' overrides are valid.",
                )
            )
        except ValueError as exc:
            items.append(
                DoctorCheckItem(
                    id="workspace_overrides",
                    category="config",
                    status="error",
                    message=str(exc),
                    remediation="Keep only 'controls_directory' and 'trace_directory' inside '.vatuta/config.yaml'.",
                )
            )
    secrets_path = _resolve_secrets_file()
    if secrets_path is not None and os.name == "posix":
        mode = stat.S_IMODE(secrets_path.stat().st_mode)
        if mode & 0o077:
            items.append(
                DoctorCheckItem(
                    id="secrets_permissions",
                    category="config",
                    status="warning",
                    message=f"Secrets file '{secrets_path}' has permissive mode {mode:o}.",
                    remediation=f"Restrict permissions with: chmod 600 {secrets_path}",
                )
            )
        else:
            items.append(
                DoctorCheckItem(
                    id="secrets_permissions",
                    category="config",
                    status="ok",
                    message=f"Secrets file '{secrets_path}' permissions are safe ({mode:o}).",
                )
            )
    return items


def _check_single_llm_role(provider: LLMProviderManager, config: VatutaConfig, role: str) -> DoctorCheckItem:
    backend = config.resolve_policy_backend(role)
    if backend is None:
        return DoctorCheckItem(
            id=f"llm_{role}",
            category="llm",
            status="error",
            message=f"Multiple 'llm_backends' configured without an explicit 'policy.{role}_backend'.",
            remediation=f"Set 'policy.{role}_backend' to one of: {', '.join(config.llm_backends)}.",
        )
    try:
        provider.validate_backends(backend, diagnostics_logger=logger)
        return DoctorCheckItem(
            id=f"llm_{role}",
            category="llm",
            status="ok",
            message=f"LLM backend '{backend}' for role '{role}' is valid and credentials are present.",
        )
    except LLMConfigurationError as exc:
        return DoctorCheckItem(
            id=f"llm_{role}",
            category="llm",
            status="error",
            message=redact_text(str(exc)),
            remediation=f"Set the missing API key env var or fix 'llm_backends.{backend}' in config.",
        )


def _check_llm_backends(config: VatutaConfig) -> list[DoctorCheckItem]:
    if not config.llm_backends:
        return [
            DoctorCheckItem(
                id="llm_config",
                category="llm",
                status="warning",
                message="No 'llm_backends:' configured; 'query' and 'sources' work, but 'create'/'execute' need an LLM.",
                remediation="Add a top-level 'llm_backends:' section and set policy.creation_backend / evaluation_backend.",
            )
        ]
    provider = LLMProviderManager(config.llm_backends)
    return [_check_single_llm_role(provider, config, role) for role in ("creation", "evaluation")]


def _check_docker_daemon(
    mcp_servers: Mapping[str, MCPServerConfig], evidence_tools: dict[str, list[str]]
) -> list[DoctorCheckItem]:
    uses_docker = any(isinstance(mcp_servers.get(name), MCPContainerConfig) for name in evidence_tools)
    if not uses_docker:
        return []
    try:
        import docker

        client = docker.from_env()
        client.ping()
        return [
            DoctorCheckItem(
                id="docker_daemon",
                category="mcp",
                status="ok",
                message="Docker daemon is reachable for configured docker_stdio MCP servers.",
            )
        ]
    except Exception as exc:
        return [
            DoctorCheckItem(
                id="docker_daemon",
                category="mcp",
                status="error",
                message=f"Docker daemon is unavailable: {redact_text(str(exc))}",
                remediation="Start Docker or switch MCP servers to pre-running streamable_http endpoints.",
            )
        ]


def _checks_from_sources(sources_servers: list[Any]) -> list[DoctorCheckItem]:
    if not sources_servers:
        return [
            DoctorCheckItem(
                id="mcp_evidence_tools",
                category="mcp",
                status="warning",
                message="No policy.evidence_tools configured.",
                remediation="Configure mcp_servers and policy.evidence_tools to enable create and execute.",
            )
        ]
    items: list[DoctorCheckItem] = []
    for srv in sources_servers:
        if srv.ready:
            items.append(
                DoctorCheckItem(
                    id=f"mcp_{srv.server}",
                    category="mcp",
                    status="ok",
                    message=f"MCP server '{srv.server}' ({srv.transport}) passed safeguards and env checks.",
                )
            )
            continue
        reasons = []
        if srv.safeguard_error:
            reasons.append(srv.safeguard_error)
        if srv.missing_env:
            reasons.append(f"missing env vars: {', '.join(srv.missing_env)}")
        remediation = (
            f"Export {', '.join(srv.missing_env)} and re-run."
            if srv.missing_env and not srv.safeguard_error
            else f"Fix '{srv.server}' configuration in mcp_servers / policy.evidence_tools."
        )
        items.append(
            DoctorCheckItem(
                id=f"mcp_{srv.server}",
                category="mcp",
                status="error",
                message=f"MCP server '{srv.server}' is not ready: {'; '.join(reasons) or 'unknown issue'}.",
                remediation=remediation,
            )
        )
    return items


def _check_live_llm(config: VatutaConfig) -> list[DoctorCheckItem]:
    if not config.llm_backends:
        return []
    provider = LLMProviderManager(config.llm_backends)
    roles = {role: config.resolve_policy_backend(role) for role in ("creation", "evaluation")}
    items: list[DoctorCheckItem] = []
    for role, backend in roles.items():
        if backend is None or backend not in config.llm_backends:
            continue
        try:
            provider.get_dspy_lm(backend, role=role, diagnostics_logger=logger)
            items.append(
                DoctorCheckItem(
                    id=f"live_llm_{role}",
                    category="live",
                    status="ok",
                    message=f"DSPy LM instantiated for role '{role}' (backend '{backend}').",
                )
            )
        except Exception as exc:
            items.append(
                DoctorCheckItem(
                    id=f"live_llm_{role}",
                    category="live",
                    status="error",
                    message=f"Failed to instantiate DSPy LM for '{role}': {redact_text(str(exc))}",
                    remediation=f"Check model settings and credentials for backend '{backend}'.",
                )
            )
    return items


def _aggregate_status_and_errors(checks: list[DoctorCheckItem]) -> tuple[str, list[ErrorDetail]]:
    error_checks = [item for item in checks if item.status == "error"]
    warning_checks = [item for item in checks if item.status == "warning"]
    errors = [
        ErrorDetail(
            code="CONFIGURATION_ERROR" if item.category in {"config", "storage", "llm"} else "EVIDENCE_UNAVAILABLE",
            stage="doctor",
            message=f"{item.id}: {item.message}",
        )
        for item in error_checks
    ]
    if error_checks:
        return "error", errors
    if warning_checks:
        return "degraded", []
    return "ok", []


async def run_policy_doctor(
    config: VatutaConfig,
    controls_dir: Path,
    trace_dir: Path,
    config_path: Optional[Path] = None,
    live: bool = False,
    server_factory: Optional[Callable[[Any], Any]] = None,
) -> PolicyDoctorResult:
    """Run offline (and optionally live) readiness diagnostics for Vatuta policy operations.

    Args:
        config (VatutaConfig): Loaded or default Vatuta configuration.
        controls_dir (Path): Resolved controls directory.
        trace_dir (Path): Resolved trace directory.
        config_path (Optional[Path]): Loaded config file path, if any.
        live (bool): When true, also probe ready MCP servers and instantiate DSPy LMs.
        server_factory (Optional[Callable[[Any], Any]]): Optional MCP client factory override for tests.

    Returns:
        PolicyDoctorResult: Structured health report with actionable remediation items.
    """
    checks: list[DoctorCheckItem] = []
    checks.extend(_check_config_and_secrets(config_path))
    checks.append(_check_directory_rw("controls_dir", "controls directory", controls_dir))
    checks.append(_check_directory_rw("trace_dir", "trace directory", trace_dir))
    checks.extend(_check_llm_backends(config))
    kwargs: dict[str, Any] = {"probe": live}
    if server_factory is not None:
        kwargs["server_factory"] = server_factory
    sources = await collect_policy_sources(config.policy, config.mcp_servers, controls_dir, **kwargs)
    checks.extend(_checks_from_sources(sources.servers))
    checks.extend(_check_docker_daemon(config.mcp_servers, config.policy.evidence_tools))
    if live:
        for srv in sources.servers:
            if srv.probe_error:
                checks.append(
                    DoctorCheckItem(
                        id=f"live_mcp_{srv.server}",
                        category="live",
                        status="error",
                        message=f"Live MCP probe failed for '{srv.server}': {srv.probe_error}",
                        remediation=f"Verify MCP server '{srv.server}' is reachable and accepts the configured auth.",
                    )
                )
            elif srv.ready:
                checks.append(
                    DoctorCheckItem(
                        id=f"live_mcp_{srv.server}",
                        category="live",
                        status="ok",
                        message=f"Live MCP probe succeeded for '{srv.server}'.",
                    )
                )
        checks.extend(_check_live_llm(config))

    status, errors = _aggregate_status_and_errors(checks)
    resolved_paths = {
        "config": str(config_path) if config_path else "",
        "controls_directory": str(controls_dir),
        "trace_directory": str(trace_dir),
    }
    return PolicyDoctorResult(
        status=status,  # type: ignore[arg-type]
        live_checked=live,
        paths=resolved_paths,
        checks=checks,
        errors=errors,
    )


def format_doctor_text(result: PolicyDoctorResult) -> str:
    """Render `PolicyDoctorResult` in concise plain text."""
    lines = [f"Policy doctor status: {result.status} (live={result.live_checked})"]
    for item in result.checks:
        tag = {"ok": "OK", "warning": "WARN", "error": "FAIL"}[item.status]
        lines.append(f"  [{tag}] {item.id}: {item.message}")
        if item.remediation:
            lines.append(f"         fix: {item.remediation}")
    return "\n".join(lines)
