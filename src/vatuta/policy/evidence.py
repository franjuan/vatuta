"""Acquire and cache validated read-only MCP evidence for one invocation."""

import copy
import json
import logging
from collections.abc import Mapping
from typing import Any, Callable, cast

from vatuta.mcp.config import MCPServerConfig
from vatuta.mcp.server import MCPServer
from vatuta.policy.config import PolicyConfig
from vatuta.policy.evidence_error import EvidenceError
from vatuta.policy.evidence_response import extract_payload, normalize_json, serialize_response
from vatuta.policy.evidence_sample import EvidenceSample
from vatuta.policy.expression_error import ExpressionError
from vatuta.policy.expressions import evaluate_completeness, render_argument_template
from vatuta.policy.json_schema import check_schema, validation_error
from vatuta.policy.launch_safeguards import check_launch_safeguards
from vatuta.policy.mcp_failures import is_unavailable
from vatuta.policy.models.evidence_declaration import EvidenceDeclaration
from vatuta.policy.models.evidence_draft import EvidenceDraft
from vatuta.policy.safe_stderr_sink import SafeStderrSink
from vatuta.policy.server_unavailable_error import ServerUnavailableError

logger = logging.getLogger(__name__)


def _policy_stderr(target: logging.Logger) -> SafeStderrSink:
    return SafeStderrSink(logging.getLogger(f"vatuta.policy.{target.name}"))


class EvidenceCollector:
    """Own MCP server connections and evidence cache for a single invocation."""

    def __init__(
        self,
        config: PolicyConfig,
        servers: Mapping[str, MCPServerConfig],
        server_factory: Callable[[Any], Any] = MCPServer,
    ) -> None:
        """Configure the evidence tool catalog, MCP servers, and the server factory."""
        self._config = config
        self._servers = servers
        self._factory = server_factory
        self._connections: dict[str, Any] = {}
        self._cache: dict[str, EvidenceSample] = {}
        self._metadata: dict[tuple[str, str], dict[str, Any]] = {}

    async def __aenter__(self) -> "EvidenceCollector":
        """Enter the invocation's evidence scope."""
        return self

    async def __aexit__(self, *args: Any) -> None:
        """Close every server started by this collector."""
        for server in reversed(list(self._connections.values())):
            await _stop(server)
        self._connections.clear()
        self._cache.clear()
        self._metadata.clear()

    async def _connection(self, config: MCPServerConfig) -> Any:
        if config.name not in self._connections:
            server = (
                MCPServer(config, errlog_factory=_policy_stderr)
                if self._factory is MCPServer
                else self._factory(config)
            )
            try:
                await server.start()
            except Exception as exc:
                await _stop(server)
                raise ServerUnavailableError(config.name, "Connection failed.") from exc
            self._connections[config.name] = server
        return self._connections[config.name]

    async def acquire(self, declaration: EvidenceDeclaration, parameters: dict[str, Any]) -> Any:
        """Return complete evidence for the declaration, checking cache hits independently."""
        sample = await self.sample(declaration, parameters)
        require_complete(declaration, sample)
        return sample.data

    async def sample(self, declaration: EvidenceDraft, parameters: dict[str, Any]) -> EvidenceSample:
        """Fetch an authorized JSON response for discovery or completeness evaluation."""
        config = self._servers.get(declaration.server)
        if config is None or declaration.tool not in self._config.evidence_tools.get(declaration.server, []):
            raise EvidenceError("EVIDENCE_SERVER_NOT_ALLOWED", "Evidence server or tool is not authorized.")
        check_launch_safeguards(config, declaration.tool)
        arguments = _arguments(declaration, parameters)
        key = json.dumps([declaration.server, declaration.tool, arguments], sort_keys=True, allow_nan=False)
        if key not in self._cache:
            server = await self._connection(config)
            self._cache[key] = await _fetch(server, declaration, arguments, self._metadata)
        return copy.deepcopy(self._cache[key])

    async def inspect_tools(self, selections: list[tuple[str, str]]) -> dict[str, Any]:
        """Connect lazily to selected servers and return cached live metadata for chosen tools."""
        result: dict[str, Any] = {}
        listed_servers: set[str] = set()
        for server_name, tool_name in selections:
            config = self._servers.get(server_name)
            if config is None or tool_name not in self._config.evidence_tools.get(server_name, []):
                raise EvidenceError("EVIDENCE_SERVER_NOT_ALLOWED", "Evidence server or tool is not authorized.")
            check_launch_safeguards(config, tool_name)
            key = (server_name, tool_name)
            if key not in self._metadata and server_name not in listed_servers:
                server = await self._connection(config)
                try:
                    tools = await server.list_tools()
                except Exception as exc:
                    if is_unavailable(exc):
                        raise ServerUnavailableError(server_name, "Connection interrupted or timed out.") from exc
                    raise EvidenceError("EVIDENCE_TOOL_ERROR", "Failed to list live MCP tools.") from exc
                for tool in tools.tools:
                    self._metadata[(server_name, tool.name)] = {
                        "description": tool.description,
                        "inputSchema": tool.inputSchema,
                        "outputSchema": tool.outputSchema,
                    }
                listed_servers.add(server_name)
            metadata = self._metadata.get(key)
            if metadata is not None:
                result.setdefault(server_name, {})[tool_name] = copy.deepcopy(metadata)
        return result

    def known_metadata(self, drafts: list[EvidenceDraft]) -> dict[str, Any]:
        """Return live metadata already discovered for the selected server and tool pairs."""
        result: dict[str, Any] = {}
        for draft in drafts:
            metadata = self._metadata.get((draft.server, draft.tool))
            if metadata is not None:
                result.setdefault(draft.server, {})[draft.tool] = copy.deepcopy(metadata)
        return result


def _arguments(declaration: EvidenceDraft, parameters: dict[str, Any]) -> dict[str, Any]:
    arguments: dict[str, Any] = {}
    for name, binding in declaration.arguments.items():
        if binding.has_literal:
            arguments[name] = binding.literal
        elif binding.parameter is not None and binding.parameter in parameters:
            arguments[name] = parameters[binding.parameter]
        elif binding.template is not None:
            try:
                arguments[name] = render_argument_template(binding.template, parameters)
            except ExpressionError as exc:
                raise EvidenceError("EVIDENCE_INVALID_ARGUMENTS", str(exc)) from exc
    return cast(dict[str, Any], normalize_json(arguments))


async def _stop(server: Any) -> None:
    try:
        await server.stop()
    except Exception:
        logger.warning("MCP evidence server cleanup failed; diagnostic content suppressed")


async def _fetch(
    server: Any,
    declaration: EvidenceDraft,
    arguments: dict[str, Any],
    known_metadata: dict[tuple[str, str], dict[str, Any]],
) -> EvidenceSample:
    try:
        tools = await server.list_tools()
        tool = next((item for item in tools.tools if item.name == declaration.tool), None)
        if tool is None:
            raise EvidenceError("EVIDENCE_INVALID_ARGUMENTS", "Evidence tool is missing from the live tool catalog.")
        metadata = {"description": tool.description, "inputSchema": tool.inputSchema, "outputSchema": tool.outputSchema}
        known_metadata[(declaration.server, declaration.tool)] = metadata
        if not _valid_live_schema(tool.inputSchema, arguments):
            raise EvidenceError("EVIDENCE_INVALID_ARGUMENTS", "Evidence arguments do not match the live tool schema.")
        response = await server.call_tool(declaration.tool, arguments)
    except EvidenceError:
        raise
    except Exception as exc:
        if is_unavailable(exc):
            raise ServerUnavailableError(declaration.server, "Connection interrupted or timed out.") from exc
        raise EvidenceError("EVIDENCE_TOOL_ERROR", "Evidence tool call failed.") from exc
    if response.isError:
        raise EvidenceError("EVIDENCE_TOOL_ERROR", "Evidence tool returned an error.")
    return EvidenceSample(extract_payload(response), arguments, serialize_response(response), metadata)


def require_complete(declaration: EvidenceDeclaration, sample: EvidenceSample) -> None:
    """Reject an incomplete or indeterminate response for the current declaration."""
    complete = evaluate_completeness(declaration.complete_when, sample.data, sample.arguments, sample.response)
    if complete is False:
        raise EvidenceError("EVIDENCE_INCOMPLETE", "Evidence is incomplete.")
    if complete is None:
        raise EvidenceError("EVIDENCE_INCOMPLETE", "Evidence completeness is unknown.")


def _valid_live_schema(schema: dict[str, Any], arguments: dict[str, Any]) -> bool:
    try:
        check_schema(schema)
        return validation_error(schema, arguments) is None
    except (ValueError, TypeError):
        return False
