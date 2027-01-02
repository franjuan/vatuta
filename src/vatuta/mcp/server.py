"""MCP Server lifecycle and execution management."""

import asyncio
import logging
import os
from typing import Any, Callable, Optional, TextIO, cast

import httpx
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from mcp.types import ClientCapabilities
from pydantic import AnyUrl

from vatuta.mcp.config import MCPContainerConfig, MCPHttpConfig, MCPServerConfig, is_item_allowed
from vatuta.utils.logging_config import LoggerWriter

logger = logging.getLogger(__name__)


def _docker_client() -> Any:
    """Lazily import docker and return a Docker SDK client from the environment."""
    import docker

    return docker.from_env()


def check_image_exists(image: str) -> bool:
    """Check if the Docker image exists locally."""
    import docker.errors

    try:
        client = _docker_client()
        client.images.get(image)
        return True
    except docker.errors.ImageNotFound:
        return False
    except docker.errors.APIError as e:
        raise RuntimeError(f"Docker API error while checking image '{image}': {e}") from e


def pull_docker_image(image: str) -> None:
    """Pull the specified Docker image from the registry."""
    import docker.errors

    try:
        client = _docker_client()
        logger.info("Pulling image %s...", image)
        client.images.pull(image)
    except docker.errors.APIError as e:
        raise RuntimeError(f"Docker API error while pulling image '{image}': {e}") from e


def get_image_digest(image: str) -> str:
    """Get the RepoDigest of a Docker image to pin it securely."""
    import docker.errors

    try:
        client = _docker_client()
        img = client.images.get(image)
        digests = img.attrs.get("RepoDigests", [])
        if digests:
            return str(digests[0])
        # Fallback to provided image tag/name if no digest is found (e.g. locally built)
        return image
    except docker.errors.APIError as e:
        raise RuntimeError(f"Docker API error while getting digest for '{image}': {e}") from e


def cleanup_existing_container(container_name: str) -> None:
    """Remove any existing container with the given name if it exists (stopped or running)."""
    import docker.errors

    try:
        client = _docker_client()
        container = client.containers.get(container_name)
        container.remove(force=True)
    except docker.errors.NotFound:
        pass
    except docker.errors.APIError:
        pass


def ensure_image_available(config: MCPContainerConfig) -> str:
    """Ensure image is available locally and return its resolved RepoDigest."""
    # Cleanup any leftover container from a previous run with the same instance name
    cleanup_existing_container(f"vatuta-mcp-{config.name}")

    # If the image is already pinned with a digest, just ensure it exists
    if "@sha256:" in config.image:
        if not check_image_exists(config.image):
            if config.auto_pull:
                pull_docker_image(config.image)
            else:
                raise RuntimeError(f"Image {config.image} not found locally and auto_pull is disabled.")
        return config.image

    # For tag-based images, check if it exists or pull it, then resolve digest
    if config.auto_pull:
        pull_docker_image(config.image)
    elif not check_image_exists(config.image):
        raise RuntimeError(f"Image {config.image} not found locally and auto_pull is disabled.")

    return get_image_digest(config.image)


def build_docker_mcp_params(config: MCPContainerConfig, resolved_image: str) -> StdioServerParameters:
    """Build the Docker parameters for the stdio_client MCP connection."""
    args = [
        "run",
        "-i",
        "--rm",
        "--pull=never",
    ]

    # Name for container uniqueness
    args.append(f"--name=vatuta-mcp-{config.name}")

    if not config.allow_network:
        args.append("--network=none")

    if config.read_only:
        args.append("--read-only")
        args.append(f"--tmpfs=/tmp:{config.tmpfs_options}")

    args.append(f"--user={config.user}")

    for cap in config.cap_drop:
        args.append(f"--cap-drop={cap}")

    args.extend(
        [
            "--security-opt=no-new-privileges=true",
            "--security-opt=seccomp=builtin",
            f"--pids-limit={config.pids_limit}",
            f"--memory={config.memory}",
            f"--memory-swap={config.memory_swap}",
            f"--cpus={config.cpus}",
            f"--ulimit=nofile={config.nofile}",
        ]
    )

    # Mounts
    for src, dst, mode in config.mounts:
        args.append(f"--mount=type=bind,src={src},dst={dst},readonly={'true' if mode == 'ro' else 'false'}")

    # Environment variables passthrough from host (explicitly forwarded to the docker subprocess)
    env = get_default_environment()
    for env_var in config.env_passthrough:
        if env_var in os.environ:
            args.extend(["-e", env_var])
            env[env_var] = os.environ[env_var]

    args.append(resolved_image)
    if config.args:
        args.extend([os.path.expandvars(a) for a in config.args])

    return StdioServerParameters(command="docker", args=args, env=env)


def _resolve_http_headers(config: MCPHttpConfig) -> dict[str, str]:
    """Resolve HTTP authentication headers from host environment variables."""
    headers: dict[str, str] = {}
    if config.bearer_token_env:
        token = os.environ.get(config.bearer_token_env, "").strip()
        if not token:
            raise RuntimeError(
                f"Missing required environment variable '{config.bearer_token_env}' for MCP server '{config.name}'."
            )
        headers["Authorization"] = f"Bearer {token}"
    for header, env_name in config.headers_from_env.items():
        val = os.environ.get(env_name, "").strip()
        if not val:
            raise RuntimeError(f"Missing required environment variable '{env_name}' for MCP server '{config.name}'.")
        headers[header] = val
    return headers


class MCPServer:
    """Main class for managing an MCP server lifecycle and client session."""

    def __init__(
        self,
        config: MCPServerConfig,
        capabilities: Optional[ClientCapabilities] = None,
        errlog_factory: Optional[Callable[[logging.Logger], Any]] = None,
    ):
        """Initialize the MCP Server.

        Args:
            config: Server transport configuration (`MCPContainerConfig` or `MCPHttpConfig`).
            capabilities: Optional explicit client capabilities.
            errlog_factory: Optional factory receiving the per-server logger and returning the stderr sink
                (defaults to `LoggerWriter`, which logs container stderr lines).
        """
        self.config = config
        self._errlog_factory = errlog_factory
        # Explicit client capabilities (defaults to empty ClientCapabilities with no capabilities enabled)
        self.capabilities = capabilities or ClientCapabilities()
        self._exit_stack: Optional[Any] = None
        self.session: Optional[ClientSession] = None

        # Internally manage the transport context managers
        self._stdio_cm: Optional[Any] = None
        self._http_client: Optional[httpx.AsyncClient] = None
        self._session_cm: Optional[Any] = None
        self._errlog: Optional[Any] = None

    async def __aenter__(self) -> "MCPServer":
        """Start the MCP server and initialize the session."""
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Stop the MCP server and clean up resources."""
        await self.stop()

    async def start(self) -> None:
        """Start the server process/connection and initialize the MCP session."""
        if self.session is not None:
            return  # Already started

        if isinstance(self.config, MCPHttpConfig):
            headers = _resolve_http_headers(self.config)
            self._http_client = create_mcp_http_client(
                headers=headers or None,
                timeout=httpx.Timeout(self.config.timeout_seconds),
            )
            self._stdio_cm = streamable_http_client(self.config.url, http_client=self._http_client)
            read_stream, write_stream, *_ = await self._stdio_cm.__aenter__()
        else:
            # Offload image management (synchronous docker SDK calls) to a thread to avoid blocking asyncio
            resolved_image = await asyncio.to_thread(ensure_image_available, self.config)
            server_params = build_docker_mcp_params(self.config, resolved_image)

            # Redirect container stderr stream to a dedicated logger for this MCP server instance
            mcp_logger = logging.getLogger(f"external.mcp.{self.config.name}")
            factory = self._errlog_factory or (lambda target: LoggerWriter(target, level=logging.INFO))
            self._errlog = factory(mcp_logger)

            self._stdio_cm = stdio_client(server_params, errlog=cast(TextIO, self._errlog))
            read_stream, write_stream = await self._stdio_cm.__aenter__()

        self._session_cm = ClientSession(read_stream, write_stream)
        self.session = await self._session_cm.__aenter__()

        await self.session.initialize()

    async def stop(self) -> None:
        """Stop the server and cleanup."""
        if self._session_cm is not None:
            try:
                await asyncio.wait_for(self._session_cm.__aexit__(None, None, None), timeout=2.0)
            except Exception:
                pass
            self._session_cm = None
            self.session = None

        # Ensure leftover container is removed FIRST so stdio_client doesn't hang waiting for it
        if isinstance(self.config, MCPContainerConfig):
            await asyncio.to_thread(cleanup_existing_container, f"vatuta-mcp-{self.config.name}")

        if self._stdio_cm is not None:
            try:
                await asyncio.wait_for(self._stdio_cm.__aexit__(None, None, None), timeout=2.0)
            except Exception:
                pass
            self._stdio_cm = None

        if self._http_client is not None:
            try:
                await asyncio.wait_for(self._http_client.aclose(), timeout=2.0)
            except Exception:
                pass
            self._http_client = None

        if hasattr(self, "_errlog") and self._errlog is not None:
            self._errlog.close()
            self._errlog = None

    async def list_tools(self) -> Any:
        """List available tools from the MCP server, filtered by whitelist configuration."""
        if not self.session:
            raise RuntimeError("MCP session not started.")
        result = await self.session.list_tools()
        if self.config.allowed_tools is not None:
            result.tools = [t for t in result.tools if is_item_allowed(t.name, self.config.allowed_tools)]
        return result

    async def list_prompts(self) -> Any:
        """List available prompts from the MCP server, filtered by whitelist configuration."""
        if not self.session:
            raise RuntimeError("MCP session not started.")
        result = await self.session.list_prompts()
        if self.config.allowed_prompts is not None:
            result.prompts = [p for p in result.prompts if is_item_allowed(p.name, self.config.allowed_prompts)]
        return result

    async def list_resources(self) -> Any:
        """List available resources from the MCP server, filtered by whitelist configuration."""
        if not self.session:
            raise RuntimeError("MCP session not started.")
        result = await self.session.list_resources()
        if self.config.allowed_resources is not None:
            result.resources = [
                r
                for r in result.resources
                if is_item_allowed(str(r.uri), self.config.allowed_resources)
                or is_item_allowed(r.name, self.config.allowed_resources)
            ]
        return result

    async def call_tool(self, name: str, arguments: Optional[dict[str, Any]] = None) -> Any:
        """Call a specific tool on the MCP server if authorized by whitelist configuration."""
        if not self.session:
            raise RuntimeError("MCP session not started.")
        if not is_item_allowed(name, self.config.allowed_tools):
            raise ValueError(f"Tool '{name}' is not allowed by security whitelist configuration.")
        timeout = self.config.timeout_seconds if isinstance(self.config, MCPHttpConfig) else 60.0
        try:
            # Add a bounded timeout to prevent infinite hangs if the server gets stuck (e.g. DNS issues)
            return await asyncio.wait_for(self.session.call_tool(name, arguments or {}), timeout=timeout)
        except asyncio.TimeoutError:
            raise RuntimeError(f"Tool '{name}' execution timed out after {timeout:.0f} seconds.") from None

    async def get_prompt(self, name: str, arguments: Optional[dict[str, str]] = None) -> Any:
        """Get a specific prompt from the MCP server if authorized by whitelist configuration."""
        if not self.session:
            raise RuntimeError("MCP session not started.")
        if not is_item_allowed(name, self.config.allowed_prompts):
            raise ValueError(f"Prompt '{name}' is not allowed by security whitelist configuration.")
        return await self.session.get_prompt(name, arguments or {})

    async def read_resource(self, uri: str) -> Any:
        """Read a specific resource from the MCP server by its URI if authorized by whitelist configuration."""
        if not self.session:
            raise RuntimeError("MCP session not started.")
        if not is_item_allowed(uri, self.config.allowed_resources):
            raise ValueError(f"Resource URI '{uri}' is not allowed by security whitelist configuration.")
        return await self.session.read_resource(AnyUrl(uri))
