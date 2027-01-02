"""Provenance of a control back to the policy text."""

from pydantic import Field

from vatuta.policy.models.policy_model import PolicyModel


class ControlSource(PolicyModel):
    """Policy provenance: policy identifier, rule identifier, and the source excerpt."""

    policy: str = Field(..., min_length=1, description="Policy identifier.")
    rule: str = Field(..., min_length=1, description="Rule identifier inside the policy.")
    excerpt: str = Field(..., min_length=1, description="Excerpt of the policy text that states the obligation.")
