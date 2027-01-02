"""Configuration and path validation for MCP containers."""

import re
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Union
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, field_validator, model_validator

_ENV_VAR_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET_PREFIX = re.compile(r"^(?:gh[pousr]_|github_pat_|xox[abprs]_|AIza|AKIA)")
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

DEFAULT_FORBIDDEN_EXACT_PATHS: set[str] = {
    "/",
    "/etc",
    "/root",
    "/sys",
    "/proc",
    "/dev",
    "/boot",
    "/home",
    "/var",
    "/run",
}

DEFAULT_FORBIDDEN_PATH_PREFIXES: tuple[str, ...] = (
    "/etc/",
    "/root/",
    "/sys/",
    "/proc/",
    "/dev/",
    "/boot/",
    "/run/",
    "/var/run/",
    "/var/lib/docker",
    "/var/log",
    "/var/backups",
)


def is_item_allowed(item_id: str, whitelist_patterns: Optional[list[str]] = None) -> bool:
    """Check if an item identifier matches any regex pattern in a whitelist.

    If whitelist_patterns is None, all items are allowed by default.

    Args:
        item_id: The identifier string (e.g. tool name, prompt name, or resource URI/name).
        whitelist_patterns: Optional list of regex patterns allowed.

    Returns:
        bool: True if item_id matches at least one regex in whitelist_patterns or if whitelist is None.
    """
    if whitelist_patterns is None:
        return True

    for pattern in whitelist_patterns:
        try:
            if re.search(pattern, item_id):
                return True
        except re.error:
            continue

    return False


def is_forbidden_host_path(
    src: str,
    forbidden_exact: Optional[set[str]] = None,
    forbidden_prefixes: Optional[tuple[str, ...]] = None,
) -> bool:
    """Validate that the source path is not a forbidden host path.

    Args:
        src: The host path to validate.
        forbidden_exact: Set of strictly forbidden exact paths.
        forbidden_prefixes: Tuple of strictly forbidden path prefixes.

    Returns:
        bool: True if the path is forbidden, False otherwise.
    """
    if not src:
        return True

    if "docker.sock" in src:
        return True

    # Use defaults if not provided
    exact_paths = forbidden_exact if forbidden_exact is not None else DEFAULT_FORBIDDEN_EXACT_PATHS
    prefixes = forbidden_prefixes if forbidden_prefixes is not None else DEFAULT_FORBIDDEN_PATH_PREFIXES

    try:
        # Resolve path to catch '..' and symlinks (e.g. /var/run -> /run)
        resolved = str(Path(src).resolve())
    except Exception:
        # If path resolution fails (e.g. invalid chars), deny it
        return True

    if "docker.sock" in resolved:
        return True

    if resolved in exact_paths:
        return True

    for prefix in prefixes:
        # Ensure prefix match happens at a directory boundary
        # For example, prefix "/var/run/" matches "/var/run/docker.sock"
        if resolved == prefix.rstrip("/") or resolved.startswith(prefix if prefix.endswith("/") else prefix + "/"):
            return True

    return False


def is_safe_mcp_http_url(url: str) -> bool:
    """Return True when `url` is HTTPS, or HTTP strictly on a loopback host, with no embedded credentials."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.username or parsed.password or not parsed.hostname:
        return False
    host = parsed.hostname.lower().strip("[]")
    if parsed.scheme == "https":
        return True
    if parsed.scheme == "http":
        return host in _LOOPBACK_HOSTS
    return False


class MCPContainerConfig(BaseModel):
    """Configuration model for an MCP Docker container execution."""

    name: str = Field(..., description="Unique name/ID for this MCP server instance.")
    transport: Literal["docker_stdio"] = Field(default="docker_stdio", description="Container stdio transport.")
    image: str = Field(..., description="The Docker image to execute.")
    auto_pull: bool = Field(default=True, description="Whether to automatically check and pull the image.")
    allow_network: bool = Field(default=False, description="Whether the container has network access.")
    read_only: bool = Field(default=True, description="Whether the container filesystem is strictly read-only.")
    tmpfs_options: str = Field(default="rw,noexec,nosuid,nodev,size=64m", description="Tmpfs mount for /tmp.")
    user: str = Field(default="1000:1000", description="User and group IDs for container execution.")
    cap_drop: list[str] = Field(default_factory=lambda: ["ALL"], description="Linux capabilities to drop.")
    pids_limit: int = Field(default=64, description="Maximum number of PIDs.")
    memory: str = Field(default="128m", description="Memory limit.")
    memory_swap: str = Field(default="128m", description="Swap limit.")
    cpus: str = Field(default="0.25", description="CPU quota.")
    nofile: str = Field(default="128:128", description="Ulimit configuration for open files.")

    # Mount configuration: list of (host_path, container_path, mode)
    mounts: list[tuple[str, str, str]] = Field(default_factory=list, description="Volume bind mounts.")

    # Command line arguments to pass to the container
    args: list[str] = Field(default_factory=list, description="Command line arguments passed to the container.")

    # Environment variables to pass through from host environment
    env_passthrough: list[str] = Field(
        default_factory=list,
        description="Host environment variable names passed through to the container.",
    )

    # Security configuration
    forbidden_exact_paths: set[str] = Field(
        default_factory=lambda: DEFAULT_FORBIDDEN_EXACT_PATHS.copy(),
        description="Exact host paths forbidden from being mounted.",
    )
    forbidden_path_prefixes: tuple[str, ...] = Field(
        default=DEFAULT_FORBIDDEN_PATH_PREFIXES,
        description="Path prefixes forbidden from being mounted.",
    )

    # Whitelist filtering configuration (regex patterns)
    allowed_tools: Optional[list[str]] = Field(
        default=None,
        description="Optional list of regex patterns to whitelist allowed tools.",
    )
    allowed_prompts: Optional[list[str]] = Field(
        default=None,
        description="Optional list of regex patterns to whitelist allowed prompts.",
    )
    allowed_resources: Optional[list[str]] = Field(
        default=None,
        description="Optional list of regex patterns to whitelist allowed resources.",
    )

    @model_validator(mode="after")
    def validate_mounts(self) -> "MCPContainerConfig":
        """Validate all configured mounts against security rules."""
        for mount in self.mounts:
            if len(mount) != 3:
                raise ValueError(f"Mount must be a 3-tuple (src, dst, mode), got: {mount}")
            src, _, mode = mount
            if mode != "ro":
                raise ValueError(f"All MCP mounts must be read-only ('ro'), got mode: {mode}")

            if is_forbidden_host_path(src, self.forbidden_exact_paths, self.forbidden_path_prefixes):
                raise ValueError(f"Host path '{src}' is forbidden by security rules.")
        return self

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCPContainerConfig":
        """Create a configuration instance from a dictionary.

        Args:
            data: The configuration dictionary (e.g. from YAML).

        Returns:
            MCPContainerConfig: Validated configuration object.
        """
        return cls(**data)


class MCPHttpConfig(BaseModel):
    """Configuration model for a pre-running or remote Streamable HTTP MCP server."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Unique name/ID for this MCP server instance.")
    transport: Literal["streamable_http"] = Field(default="streamable_http", description="Streamable HTTP transport.")
    url: str = Field(..., description="MCP Streamable HTTP endpoint URL (https:// remote, http:// loopback-only).")
    headers_from_env: dict[str, str] = Field(
        default_factory=dict,
        description="Map of HTTP header name to host environment variable name containing the secret.",
    )
    bearer_token_env: Optional[str] = Field(
        default=None,
        description="Host environment variable name whose value is sent as Authorization: Bearer <token>.",
    )
    timeout_seconds: float = Field(default=60.0, gt=0.0, description="Request timeout in seconds.")
    allowed_tools: Optional[list[str]] = Field(
        default=None,
        description="Optional list of regex patterns to whitelist allowed tools.",
    )
    allowed_prompts: Optional[list[str]] = Field(
        default=None,
        description="Optional list of regex patterns to whitelist allowed prompts.",
    )
    allowed_resources: Optional[list[str]] = Field(
        default=None,
        description="Optional list of regex patterns to whitelist allowed resources.",
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        """Require HTTPS for remote servers and allow HTTP only on loopback hosts without embedded credentials."""
        cleaned = value.strip()
        if not is_safe_mcp_http_url(cleaned):
            raise ValueError(
                "MCP streamable_http url must use https:// (or http:// on loopback only) without embedded credentials."
            )
        return cleaned

    @field_validator("bearer_token_env")
    @classmethod
    def validate_bearer_token_env(cls, value: Optional[str]) -> Optional[str]:
        """Ensure bearer_token_env is an environment variable identifier rather than a literal secret."""
        if value is not None and (not _ENV_VAR_NAME.fullmatch(value) or _SECRET_PREFIX.match(value)):
            raise ValueError("bearer_token_env must be a valid environment variable name, not a literal secret.")
        return value

    @field_validator("headers_from_env")
    @classmethod
    def validate_headers_from_env(cls, value: dict[str, str]) -> dict[str, str]:
        """Ensure headers_from_env maps header names to environment variable identifiers."""
        for header, env_name in value.items():
            if not header.strip():
                raise ValueError("HTTP header name in headers_from_env cannot be empty.")
            if not _ENV_VAR_NAME.fullmatch(env_name) or _SECRET_PREFIX.match(env_name):
                raise ValueError(
                    f"headers_from_env['{header}'] must name an environment variable, not a literal secret."
                )
        return value


def _mcp_transport_discriminator(value: Any) -> str:
    if isinstance(value, MCPHttpConfig):
        return "streamable_http"
    if isinstance(value, MCPContainerConfig):
        return "docker_stdio"
    if isinstance(value, dict):
        transport = value.get("transport")
        if transport in {"docker_stdio", "streamable_http"}:
            return str(transport)
        if "url" in value and "image" not in value:
            return "streamable_http"
    return "docker_stdio"


MCPServerConfig = Annotated[
    Union[
        Annotated[MCPContainerConfig, Tag("docker_stdio")],
        Annotated[MCPHttpConfig, Tag("streamable_http")],
    ],
    Discriminator(_mcp_transport_discriminator),
]
