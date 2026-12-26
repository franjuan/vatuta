"""Launch safeguards for read-only evidence MCP servers (validated before any container starts)."""

import re
from typing import Callable

from src.mcp.config import MCPContainerConfig, is_item_allowed
from src.policy.evidence_error import EvidenceError

_DIGEST = re.compile(r"@sha256:[0-9a-fA-F]{64}$")
_LIMIT = re.compile(r"^(\d+(?:\.\d+)?)[bkmgBKMG]?$")
_ROOT_USERS = {"", "0", "root"}


def _digest_pinned(server: MCPContainerConfig) -> bool:
    return _DIGEST.search(server.image) is not None


def _explicit_allowlist(server: MCPContainerConfig) -> bool:
    return server.allowed_tools is not None


def _non_root(server: MCPContainerConfig) -> bool:
    return server.user.split(":", 1)[0].strip().lower() not in _ROOT_USERS


def _drops_all_caps(server: MCPContainerConfig) -> bool:
    return any(cap.strip().upper() == "ALL" for cap in server.cap_drop)


def _read_only_root(server: MCPContainerConfig) -> bool:
    return server.read_only is True


def _positive_limit(value: str) -> bool:
    match = _LIMIT.match(str(value).strip())
    return match is not None and float(match.group(1)) > 0


def _resource_limits(server: MCPContainerConfig) -> bool:
    return _positive_limit(server.memory) and _positive_limit(server.cpus)


def _network_decision_explicit(server: MCPContainerConfig) -> bool:
    return isinstance(server.allow_network, bool)


_CHECKS: tuple[tuple[Callable[[MCPContainerConfig], bool], str], ...] = (
    (_digest_pinned, "image must be pinned by digest (name@sha256:<64 hex>)"),
    (_explicit_allowlist, "an explicit allowed_tools list is required"),
    (_non_root, "container must run as a non-root user"),
    (_drops_all_caps, "cap_drop must include ALL"),
    (_read_only_root, "container root filesystem must be read-only"),
    (_resource_limits, "memory and cpus limits must be set"),
    (_network_decision_explicit, "allow_network must be a boolean (network is denied unless explicitly true)"),
)


def check_launch_safeguards(server: MCPContainerConfig, tool: str) -> None:
    """Validate the container launch configuration and tool allowlist before starting a server.

    Networking is denied by default (`allow_network` false adds `--network=none`) and only enabled when the
    deployment config sets `allow_network: true` explicitly.

    Args:
        server (MCPContainerConfig): Server configuration to validate.
        tool (str): Tool the evidence declaration wants to call.

    Raises:
        EvidenceError: With `EVIDENCE_SERVER_NOT_ALLOWED` when a safeguard fails or the tool is not allowlisted.
    """
    for check, reason in _CHECKS:
        if not check(server):
            raise EvidenceError("EVIDENCE_SERVER_NOT_ALLOWED", f"MCP server '{server.name}' rejected: {reason}.")
    if not is_item_allowed(tool, server.allowed_tools):
        raise EvidenceError(
            "EVIDENCE_SERVER_NOT_ALLOWED", f"Tool '{tool}' is not in the allowed_tools of MCP server '{server.name}'."
        )
