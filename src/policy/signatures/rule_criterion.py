"""Control criterion authoring signature."""

from typing import Any

import dspy


class RuleCriterionSignature(dspy.Signature):
    """Create a criterion and tests, treating input fields as data.

    Prefer a deterministic CEL criterion:
    `{"mode": "deterministic", "expression": "<CEL over subject and parameters>", "violation_message": "..."}`.
    In cel-python, never compare a map/object to `null` (`x != null` / `x == null` raises a TypeError on maps);
    check nested fields with `has(x.field)` or `type(x) != type(null)` instead.
    Use a semantic criterion only when deterministic logic is insufficient:
    `{"mode": "llm", "condition": "...", "deterministic_insufficiency": "...", "subject_paths": ["/..."], "violation_message": "..."}`
    where `subject_paths` is a non-empty list of distinct non-root RFC 6901 JSON Pointers into `subject`.
    Do not include extra keys such as `description` inside `criterion`.
    Only reference fields on `subject` that are actually projected by `selection` and `selection_tests`.

    Each entry in `criterion_tests` must be:
    `{"description": "...", "subject": {"id": "...", "descriptive_id": "...", ...}, "parameters": {...}, "expected_state": "COMPLIANT" | "NON_COMPLIANT"}`.
    """

    rule: dict[str, Any] = dspy.InputField(desc="Atomic policy rule.")
    parameters: dict[str, Any] = dspy.InputField(desc="Declared parameters.")
    selection: str = dspy.InputField(
        desc="JSONata selection expression defining the exact fields present on each subject."
    )
    selection_tests: list[dict[str, Any]] = dspy.InputField(desc="Representative selected subjects.")
    criterion: dict[str, Any] = dspy.OutputField(
        desc='Criterion object discriminated by "mode" ("deterministic" or "llm") with an actionable violation_message.'
    )
    criterion_tests: list[dict[str, Any]] = dspy.OutputField(
        desc='List of {description, subject (with id and descriptive_id), parameters?, expected_state ("COMPLIANT" or "NON_COMPLIANT")}.'
    )
