"""Serializable inputs to a completeness expression."""

from pydantic import Field, JsonValue

from vatuta.policy.models.policy_model import PolicyModel


class CompletenessContext(PolicyModel):
    """JSONata inputs shared by live evidence and embedded tests."""

    data: JsonValue = Field(..., description="Normalized evidence payload.")
    arguments: dict[str, JsonValue] = Field(..., description="Resolved MCP arguments.")
    response: JsonValue = Field(..., description="Serialized MCP response.")
