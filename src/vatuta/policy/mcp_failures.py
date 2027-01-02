"""Classification of MCP failures: tool-level errors versus server unavailability."""

import asyncio

import anyio
import httpx
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED

from vatuta.policy.server_unavailable_error import ServerUnavailableError
from vatuta.policy.trace import redact_text

REQUEST_TIMEOUT_CODE = 408
_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    ConnectionError,
    EOFError,
    OSError,
    asyncio.TimeoutError,
    TimeoutError,
    anyio.ClosedResourceError,
    anyio.BrokenResourceError,
    anyio.EndOfStream,
    httpx.TransportError,
    httpx.TimeoutException,
)
_RUNTIME_MARKERS = ("timed out", "timeout", "not started", "closed", "disconnect")
_MAX_MESSAGE = 200


def is_unavailable(exc: BaseException) -> bool:
    """Tell whether an exception means the MCP server is unreachable rather than a tool-level problem.

    Args:
        exc (BaseException): Exception raised while starting, listing, or calling.

    Returns:
        bool: True for connection failures, disconnects, closed streams, and timeouts.
    """
    if isinstance(exc, McpError):
        return exc.error.code in (CONNECTION_CLOSED, REQUEST_TIMEOUT_CODE)
    if isinstance(exc, RuntimeError):
        return any(marker in str(exc).lower() for marker in _RUNTIME_MARKERS)
    return isinstance(exc, _TRANSPORT_ERRORS)


def unavailable_from(server: str, exc: BaseException) -> ServerUnavailableError:
    """Build a `ServerUnavailableError` with a short redacted reason.

    Args:
        server (str): Server name.
        exc (BaseException): Original failure.

    Returns:
        ServerUnavailableError: Error naming the server.
    """
    reason = redact_text(str(exc))[:_MAX_MESSAGE] or type(exc).__name__
    return ServerUnavailableError(server, f"{type(exc).__name__}: {reason}")
