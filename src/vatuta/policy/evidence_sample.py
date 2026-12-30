"""Response and associated tool metadata cached for a policy invocation."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvidenceSample:
    """A successful MCP response before control-specific completeness validation."""

    data: Any
    arguments: dict[str, Any]
    response: Any
    tool_metadata: dict[str, Any]
