"""Embedded unit test of an evidence declaration's completeness expression."""

from pydantic import Field, StrictBool

from src.policy.models.completeness_context import CompletenessContext
from src.policy.models.policy_model import PolicyModel


class CompletenessTestCase(PolicyModel):
    """Simulated response and expected completeness for one evidence declaration."""

    description: str = Field(..., min_length=1, description="What the case demonstrates.")
    evidence: str = Field(..., min_length=1, description="Name of the evidence declaration under test.")
    context: CompletenessContext = Field(..., description="Simulated inputs to the completeness expression.")
    expected_complete: StrictBool = Field(..., description="Whether the evidence should count as complete.")
