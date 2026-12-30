"""Reference from a merged parameter to a control."""

from pydantic import Field

from vatuta.policy.models.policy_model import PolicyModel


class MergedParameterControl(PolicyModel):
    """Control that declares a merged parameter."""

    control_id: str = Field(..., description="Control ID.")
    description: str = Field(..., description="Control description.")
