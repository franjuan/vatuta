"""Unit tests for the MCP Server configuration and lifecycle."""

import asyncio

import pytest
from pydantic import ValidationError

from vatuta.mcp.config import MCPContainerConfig, is_forbidden_host_path
from vatuta.mcp.server import build_docker_mcp_params


def test_is_forbidden_host_path_defaults() -> None:
    """Test path validation with default settings."""
    forbidden_paths = [
        "/",
        "/etc",
        "/etc/passwd",
        "/etc/shadow",
        "/var",
        "/var/run/docker.sock",
        "/var/lib/docker",
        "/var/log",
        "/home",
        "/root",
        "/root/.ssh",
    ]
    allowed_paths = [
        "/tmp/vatuta-mcp-test",
        "/home/user/workspace/vatuta/data",
        "/var/lib/vatuta/mcp_data",
    ]

    for path in forbidden_paths:
        assert is_forbidden_host_path(path), f"Path should be forbidden: {path}"

    for path in allowed_paths:
        assert not is_forbidden_host_path(path), f"Path should be allowed: {path}"


def test_is_forbidden_host_path_custom() -> None:
    """Test path validation with custom settings."""
    # Allow /var but block /tmp
    assert is_forbidden_host_path("/tmp/custom", forbidden_exact=set(), forbidden_prefixes=("/tmp/",))
    assert not is_forbidden_host_path("/var/lib", forbidden_exact=set(), forbidden_prefixes=())


def test_mcp_config_from_dict() -> None:
    """Test initializing config from dictionary."""
    data = {
        "name": "test-mcp",
        "image": "mcp/test:latest",
        "auto_pull": False,
        "mounts": [("/var/lib/vatuta/data", "/workspace", "ro")],
    }

    config = MCPContainerConfig.from_dict(data)
    assert config.name == "test-mcp"
    assert config.image == "mcp/test:latest"
    assert config.auto_pull is False
    assert len(config.mounts) == 1


def test_mcp_config_mount_validation() -> None:
    """Test validation of mounts in configuration."""
    data = {"name": "test-mcp", "image": "mcp/test:latest", "mounts": [("/etc", "/workspace", "ro")]}

    with pytest.raises(ValidationError, match="forbidden by security rules"):
        MCPContainerConfig.from_dict(data)

    data2 = {"name": "test-mcp", "image": "mcp/test:latest", "mounts": [("/tmp/safe", "/workspace", "rw")]}

    with pytest.raises(ValidationError, match="must be read-only"):
        MCPContainerConfig.from_dict(data2)


def test_build_docker_mcp_params() -> None:
    """Test that docker parameters are built securely."""
    config = MCPContainerConfig(
        name="test-server",
        image="mcp/test:latest",
        allow_network=False,
        mounts=[("/tmp/vatuta-mcp-test", "/workspace", "ro")],
    )

    params = build_docker_mcp_params(config, "mcp/test@sha256:12345")
    args = params.args

    # Assert critical security flags are present
    assert "-i" in args
    assert "--rm" in args
    assert "--pull=never" in args
    assert "--network=none" in args
    assert "--read-only" in args
    assert "--user=1000:1000" in args
    assert "--cap-drop=ALL" in args
    assert "--name=vatuta-mcp-test-server" in args

    # Assert mount is present
    mount_arg = "--mount=type=bind,src=/tmp/vatuta-mcp-test,dst=/workspace,readonly=true"
    assert mount_arg in args

    # Image must be at the end
    assert args[-1] == "mcp/test@sha256:12345"


def test_mcp_server_capabilities() -> None:
    """Test that MCPServer initializes with default ClientCapabilities."""
    from vatuta.mcp.server import ClientCapabilities, MCPServer

    config = MCPContainerConfig(name="test-cap", image="mcp/test:latest")
    server = MCPServer(config)
    assert isinstance(server.capabilities, ClientCapabilities)
    assert server.capabilities.experimental is None or server.capabilities.experimental == {}


def test_mcp_server_unstarted_methods() -> None:
    """Test that MCPServer methods raise RuntimeError if session is not started."""
    from vatuta.mcp.server import MCPServer

    config = MCPContainerConfig(name="test-unstarted", image="mcp/test:latest")
    server = MCPServer(config)

    with pytest.raises(RuntimeError, match="MCP session not started"):
        asyncio.run(server.get_prompt("test"))

    with pytest.raises(RuntimeError, match="MCP session not started"):
        asyncio.run(server.read_resource("test://uri"))


def test_cleanup_existing_container_nonexistent() -> None:
    """Test that cleanup_existing_container handles non-existent containers safely."""
    from vatuta.mcp.server import cleanup_existing_container

    # Should not raise any exception if container doesn't exist
    cleanup_existing_container("vatuta-mcp-nonexistent-test-container")


def test_is_item_allowed() -> None:
    """Test regex item whitelist helper function."""
    from vatuta.mcp.config import is_item_allowed

    # Allowed when whitelist is None
    assert is_item_allowed("echo", None) is True
    assert is_item_allowed("anything", None) is True

    # Regex matching
    whitelist = ["^echo$", "^jira_.*", "file://.*"]
    assert is_item_allowed("echo", whitelist) is True
    assert is_item_allowed("jira_search_issues", whitelist) is True
    assert is_item_allowed("file://workspace/doc.txt", whitelist) is True

    # Rejected items
    assert is_item_allowed("echos", whitelist) is False
    assert is_item_allowed("confluence_get_page", whitelist) is False
    assert is_item_allowed("http://example.com", whitelist) is False


def test_mcp_config_whitelist_from_dict() -> None:
    """Test parsing whitelist configuration from dictionary."""
    data = {
        "name": "test-whitelist",
        "image": "mcp/test:latest",
        "allowed_tools": ["^echo$"],
        "allowed_prompts": ["simple_.*"],
        "allowed_resources": ["test://.*"],
    }
    config = MCPContainerConfig.from_dict(data)
    assert config.allowed_tools == ["^echo$"]
    assert config.allowed_prompts == ["simple_.*"]
    assert config.allowed_resources == ["test://.*"]


def test_mcp_server_whitelist_enforcement() -> None:
    """Test that MCPServer blocks execution of unwhitelisted items."""
    from unittest.mock import MagicMock

    from vatuta.mcp.server import MCPServer

    config = MCPContainerConfig(
        name="test-whitelist-enforcement",
        image="mcp/test:latest",
        allowed_tools=["^echo$"],
        allowed_prompts=["^simple_prompt$"],
        allowed_resources=["test://static/.*"],
    )
    server = MCPServer(config)
    server.session = MagicMock()

    with pytest.raises(ValueError, match="Tool 'printEnv' is not allowed"):
        asyncio.run(server.call_tool("printEnv"))

    with pytest.raises(ValueError, match="Prompt 'complex_prompt' is not allowed"):
        asyncio.run(server.get_prompt("complex_prompt"))

    with pytest.raises(ValueError, match="Resource URI 'http://forbidden' is not allowed"):
        asyncio.run(server.read_resource("http://forbidden"))


def test_build_docker_mcp_params_env_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that env_passthrough correctly adds -e flags for variables present in os.environ."""
    monkeypatch.setenv("TEST_PASSTHROUGH_VAR", "secret_token_val")
    config = MCPContainerConfig(
        name="test-env-passthrough",
        image="mcp/test:latest",
        env_passthrough=["TEST_PASSTHROUGH_VAR", "NON_EXISTENT_VAR"],
    )
    params = build_docker_mcp_params(config, "mcp/test@sha256:12345")
    args = params.args

    assert "-e" in args
    idx = args.index("-e")
    assert args[idx + 1] == "TEST_PASSTHROUGH_VAR"
    assert "NON_EXISTENT_VAR" not in args
    assert params.env is not None
    assert params.env["TEST_PASSTHROUGH_VAR"] == "secret_token_val"
    assert "NON_EXISTENT_VAR" not in params.env


def test_build_docker_mcp_params_args_env_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that config.args correctly expands ${VAR} variables from os.environ."""
    monkeypatch.setenv("MY_SECRET_TOKEN", "supersecret123")
    config = MCPContainerConfig(
        name="test-args-expansion",
        image="mcp/test:latest",
        args=["--access-token", "${MY_SECRET_TOKEN}", "--language", "en"],
    )
    params = build_docker_mcp_params(config, "mcp/test@sha256:12345")
    args = params.args

    assert "--access-token" in args
    token_idx = args.index("--access-token")
    assert args[token_idx + 1] == "supersecret123"
    assert "${MY_SECRET_TOKEN}" not in args


def test_mcp_http_config_validation_and_discriminator() -> None:
    """MCPHttpConfig enforces HTTPS/loopback URLs, env-var-only secrets, and transport discrimination."""
    from vatuta.mcp.config import MCPHttpConfig
    from vatuta.models.config import VatutaConfig

    loopback = MCPHttpConfig(name="local", url="http://127.0.0.1:8080/mcp", allowed_tools=["^search$"])
    remote = MCPHttpConfig(
        name="remote",
        url="https://mcp.example.com/mcp",
        bearer_token_env="MCP_TOKEN",
        headers_from_env={"X-Tenant": "TENANT_ID"},
        allowed_tools=["^search$"],
    )
    assert loopback.transport == "streamable_http" and remote.bearer_token_env == "MCP_TOKEN"

    bad_urls = (
        "http://mcp.example.com/mcp",
        "https://user:pass@mcp.example.com/mcp",  # pragma: allowlist secret
        "ftp://localhost/mcp",
    )
    for bad_url in bad_urls:
        with pytest.raises(ValidationError):
            MCPHttpConfig(name="bad", url=bad_url)

    with pytest.raises(ValidationError):
        MCPHttpConfig(name="bad-secret", url="https://mcp.example.com/mcp", bearer_token_env="ghp_literal_secret")
    with pytest.raises(ValidationError):
        MCPHttpConfig(name="bad-hdr", url="https://mcp.example.com/mcp", headers_from_env={"Authorization": "Bearer x"})
    with pytest.raises(ValidationError):
        MCPHttpConfig.model_validate({"name": "bad-extra", "url": "https://mcp.example.com/mcp", "headers": {}})

    cfg = VatutaConfig.model_validate(
        {
            "mcp_servers": {
                "docker_srv": {"image": "mcp/test:latest", "allowed_tools": ["^a$"]},
                "http_srv": {
                    "transport": "streamable_http",
                    "url": "http://localhost:9000/mcp",
                    "allowed_tools": ["^b$"],
                },
            }
        }
    )
    assert isinstance(cfg.mcp_servers["docker_srv"], MCPContainerConfig)
    assert isinstance(cfg.mcp_servers["http_srv"], MCPHttpConfig)


def test_mcp_server_streamable_http_lifecycle_without_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    """MCPServer connects over streamable_http with env-resolved headers and never touches Docker."""
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock, MagicMock

    from vatuta.mcp.config import MCPHttpConfig
    from vatuta.mcp.server import MCPServer

    monkeypatch.setenv("HTTP_MCP_TOKEN", "tok-abc")
    captured: dict[str, object] = {}

    class FakeHttpClient:
        def __init__(self) -> None:
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    fake_http_client = FakeHttpClient()

    def fake_create_http_client(**kwargs: object) -> FakeHttpClient:
        captured["headers"] = kwargs.get("headers")
        return fake_http_client

    @asynccontextmanager
    async def fake_streamable_http_client(url: str, *, http_client: object = None):  # type: ignore[no-untyped-def]
        captured["url"] = url
        yield (object(), object(), lambda: "sess-1")

    fake_session = MagicMock()
    fake_session.initialize = AsyncMock()
    fake_session.list_tools = AsyncMock(return_value=MagicMock(tools=[]))

    @asynccontextmanager
    async def fake_client_session(read_stream: object, write_stream: object):  # type: ignore[no-untyped-def]
        yield fake_session

    monkeypatch.setattr("vatuta.mcp.server.create_mcp_http_client", fake_create_http_client)
    monkeypatch.setattr("vatuta.mcp.server.streamable_http_client", fake_streamable_http_client)
    monkeypatch.setattr("vatuta.mcp.server.ClientSession", fake_client_session)
    monkeypatch.setattr(
        "vatuta.mcp.server._docker_client", MagicMock(side_effect=AssertionError("Docker must not run"))
    )

    cfg = MCPHttpConfig(
        name="http-ref",
        url="http://localhost:8123/mcp",
        bearer_token_env="HTTP_MCP_TOKEN",
        allowed_tools=["^search$"],
    )

    async def run() -> None:
        async with MCPServer(cfg) as srv:
            await srv.list_tools()

    asyncio.run(run())
    assert captured["url"] == "http://localhost:8123/mcp"
    assert captured["headers"] == {"Authorization": "Bearer tok-abc"}
    assert fake_http_client.closed is True
