"""Control subject selection signature."""

from typing import Any

import dspy

from vatuta.policy.signatures.jsonata_reference import with_jsonata_reference


@with_jsonata_reference
class RuleSelectionSignature(dspy.Signature):
    """Create a JSONata subject selection and representative tests using input fields only as data.

    IMPORTANT (Selection vs. Criterion boundary): `selection` MUST return ALL in-scope candidate subjects (both
    compliant and non-compliant items), projecting each subject's `id`, `descriptive_id`, and data fields needed to
    check compliance. NEVER filter out compliant or non-compliant subjects inside `selection`—only exclude out-of-scope
    items (e.g., draft/closed items when the rule applies to open non-draft items). `criterion` decides COMPLIANT vs.
    NON_COMPLIANT for each selected subject.
    """

    rule: dict[str, Any] = dspy.InputField(desc="Atomic policy rule.")
    parameters: dict[str, Any] = dspy.InputField(desc="Declared parameters.")
    evidence: list[dict[str, Any]] = dspy.InputField(desc="Declared evidence tools.")
    observations: list[dict[str, Any]] = dspy.InputField(desc="Bounded evidence observations.")
    tool_metadata: dict[str, Any] = dspy.InputField(desc="Available MCP descriptions and schemas by evidence name.")
    feedback: str = dspy.InputField(
        desc="Compiler, schema, or test failure from a previous attempt, or an empty string on the first attempt."
    )
    selection: str = dspy.OutputField(
        desc='JSONata expression selecting subjects from root `{"evidence": {<name>: <payload>}, "parameters": {...}}`. '
        "Always access evidence strictly via `evidence.<name>` (never bare `<name>`) and parameters via `parameters.<name>` "
        "(or `$$.parameters.<name>` inside predicates). Never hardcode `parameters.*.construction_value` literals in "
        "`selection`. Join across relevant evidence sources when needed and project all "
        "fields required to evaluate the rule (plus string `id` and `descriptive_id`)."
    )
    selection_tests: list[dict[str, Any]] = dspy.OutputField(
        desc="List of {description, mock_evidence (keyed by evidence name), parameters?, and either "
        "expected_subjects (list of objects matching the exact fields projected by selection, each with string id and "
        'descriptive_id) or expected_outcome: "NOT_APPLICABLE"}. REQUIRED: include at least one populated case '
        '(non-empty expected_subjects) AND at least one case with expected_outcome: "NOT_APPLICABLE" (never use '
        "empty expected_subjects instead of expected_outcome)."
    )
