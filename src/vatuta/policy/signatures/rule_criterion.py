"""Control criterion authoring signature."""

from typing import Any

import dspy


class RuleCriterionSignature(dspy.Signature):
    """Create a criterion and tests, treating input fields as data.

    Prefer a deterministic CEL criterion:
    `{"mode": "deterministic", "expression": "<CEL over subject and parameters>", "violation_message": "..."}`
    where `expression` MUST evaluate to `true` for `COMPLIANT` and `false` for `NON_COMPLIANT`.
    In cel-python, never compare a map/object to `null` (`x != null` / `x == null` raises a TypeError on maps);
    check nested fields with `has(x.field)` or `type(x) != type(null)` instead. cel-python supports standard CEL
    only (no `.split()`, `.trim()`, or `.substring()`; use `.matches(...)` or project substrings in `selection`).
    Use a semantic criterion only when deterministic logic is insufficient:
    `{"mode": "llm", "condition": "...", "deterministic_insufficiency": "...", "subject_paths": ["/..."], "violation_message": "..."}`
    where `subject_paths` is a non-empty list of distinct non-root RFC 6901 JSON Pointers into `subject`, and any
    parameter referenced in `condition` uses `{{parameters.<name>}}` (never bare `parameters.<name>`).
    Do not include extra keys such as `description` inside `criterion`.
    Never hardcode `parameters.*.construction_value` literals inside `expression`, `condition`, or `violation_message`.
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
    feedback: str = dspy.InputField(
        desc="Compiler, schema, or test failure from a previous attempt, or an empty string on the first attempt."
    )
    criterion: dict[str, Any] = dspy.OutputField(
        desc='Criterion object discriminated by "mode" ("deterministic" or "llm") with an actionable violation_message. '
        "For deterministic CEL, `expression` MUST evaluate to `true` when the subject is COMPLIANT and `false` when "
        "NON_COMPLIANT."
    )
    criterion_tests: list[dict[str, Any]] = dspy.OutputField(
        desc='List of {description, subject (with id and descriptive_id), parameters?, expected_state ("COMPLIANT" or '
        '"NON_COMPLIANT")}. REQUIRED: include at least one COMPLIANT case AND at least one NON_COMPLIANT case.'
    )
