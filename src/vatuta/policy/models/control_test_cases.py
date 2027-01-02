"""Embedded unit tests of a control."""

from pydantic import Field, model_validator

from vatuta.policy.models.completeness_test_case import CompletenessTestCase
from vatuta.policy.models.criterion_test_case import CriterionTestCase
from vatuta.policy.models.policy_model import PolicyModel
from vatuta.policy.models.selection_test_case import SelectionTestCase


class ControlTestCases(PolicyModel):
    """Mandatory completeness, selection, and criterion tests."""

    completeness_tests: list[CompletenessTestCase] = Field(
        ..., min_length=1, description="Evidence completeness tests."
    )
    selection_tests: list[SelectionTestCase] = Field(..., description="Selection unit tests.")
    criterion_tests: list[CriterionTestCase] = Field(..., description="Criterion unit tests.")

    @model_validator(mode="after")
    def _validate_coverage(self) -> "ControlTestCases":
        if not any(case.expected_subjects for case in self.selection_tests):
            raise ValueError("selection_tests needs at least one populated case.")
        if not any(case.expected_outcome == "NOT_APPLICABLE" for case in self.selection_tests):
            raise ValueError("selection_tests needs at least one NOT_APPLICABLE case.")
        states = {case.expected_state for case in self.criterion_tests}
        if states != {"COMPLIANT", "NON_COMPLIANT"}:
            raise ValueError("criterion_tests needs at least one COMPLIANT and one NON_COMPLIANT case.")
        return self
