# YAML Control and Evaluation Contract (Schematic)

**Date**: 2026-11-20
**Models**: [data-model.md](../data-model.md) | **Example**: [reference-control.yaml](reference-control.yaml)

## 1. File & Model Basics

- **1 Control = 1 YAML File (`<id>.yaml`)**:
  - Backed by the `ControlDefinition` Pydantic v2 model (`extra='forbid'`).
  - Saved by the client under `policy.controls_directory` (or `--output-dir`), supporting nested subfolders organized by
    user use case.
- **Safe YAML Loading Rules**:
  - Reject duplicate keys, multiple documents, unsafe tags, unknown fields, recursive aliases, and non-JSON values.
  - Pre-check all target paths before saving: if any `<id>.yaml` already exists, abort with `CONTROL_FILE_EXISTS` (Exit
    `1`) and overwrite nothing.

## 2. ControlDefinition Sections

| Section | Required Content |
| --- | --- |
| Identity | `id` (`f"{policy_id}-{rule_id}"`), `description`, `tags` (`list[str]`), `source: {policy, rule, excerpt}`. |
| Parameters | Map of `{description, value_schema, required?, construction_value?, default?}`. May be empty. |
| Evidence | Non-empty list of uniquely named calls with `server`, `tool`, `arguments`, and `complete_when`. |
| Selection | JSONata expression string over `{evidence, parameters}`. |
| Criterion | Both modes require `violation_message`. See the criterion context below for mode-specific fields. |
| Test Cases | Mandatory `completeness_tests`, `selection_tests`, and `criterion_tests`, verified during creation. |
| Creation Check | `{trial: "skipped" \| "passed", criterion_executed: bool, outcome?: "NOT_APPLICABLE"}`. |

## 3. Parameter, Evidence & Expression Bindings

- **Parameter Schemas & Sharing**:
  - `value_schema` uses self-contained JSON Schema 2020-12 (no network `$ref`, no string-to-number/bool coercion).
  - Every `pattern` inside `value_schema` MUST be a valid RE2 regex (`google-re2`).
  - Control parameters are always atomic data values (never f-strings or templates).
  - A parameter with no `default` requires an explicit value unless `required: false` is set.
  - `default: null` is valid only if `value_schema` permits `null`.
  - `construction_value` is for creation trials only (optional when `trial_attempts == 0`) and never acts as an
    execution default.
  - Across rules created from the same policy, the working catalog shares a parameter name only when
    `value_schema`, `construction_value`, and `default` match; shared entries are immutable in later rules and retries.
- **Evidence Argument Bindings**:
  - Each argument in `evidence[].arguments` is exactly one of `{literal: <JSON>}`, `{parameter: <declared_name>}`,
    or `{template: "<format_string>"}`.
  - `template` uses safe `string.Formatter` syntax with bare `{param_name}` placeholders only (no dots, indexing,
    dunders, format specs, or conversions; escape literal braces as `{{` / `}}`). It requires at least one placeholder
    and substitutes scalar values only (`str`, `int`, `float`, `bool`).
  - Every string parameter referenced inside a `template` MUST declare a restrictive, non-wildcard RE2 `pattern`
    (or `enum` / `const`) in `value_schema` and must not allow `null`.
  - Omit arguments bound to absent optional parameters. Keep explicit JSON null values. Validate the resolved
    argument object against the live MCP `inputSchema` before each call.
  - Step 0, decomposition, and preliminary parameter detection use the local `policy.evidence_tools` catalog.
    Selective `list_tools()` metadata lookup runs before binding when `trial_attempts > 0`, and full argument
    validation runs before each live trial or execution call.
- **Completeness and Trace Paths**
  - Each call declares a JSONata `complete_when` over `{data, arguments, response}`. Only strict boolean
    `true` permits selection. The MCP command handles pagination when requested scope requires it.
    A partial response yields `EVIDENCE_INCOMPLETE`.
  - Optional `trace_safe_text_paths` and `trace_redact_paths` are RFC 6901 JSON Pointers into the evidence payload.
    A non-empty safe-text list masks other text. Explicit redaction wins on overlap. Empty or omitted lists
    preserve all fields subject to global credential and token redaction.
- **Selection Context (JSONata)**:
  - Root context: `{evidence: {<name>: <normalized_json>}, parameters: {<name>: <resolved_value>}}` (scoped to this
    control's declared parameters).
  - Non-deterministic builtins (`now`, `millis`, `random`, `shuffle`, `eval`) are disabled.
- **Criterion Context (CEL vs LLM)**:
  - **`mode: "deterministic"` (CEL)**: Evaluated with `{subject, parameters}` activation.
  - **`mode: "llm"` (DSPy `SemanticCriterionSignature`)**: Requires `subject_paths`, a non-empty list of distinct,
    non-root RFC 6901 JSON Pointers relative to the subject. Send one subject as a map from pointers to values.
    For example, `subject_paths: ["/title"]` yields `{"/title": "Change request"}`. Send it with the rendered
    `condition` and `subject_ref`. An absent target yields subject-level `ERROR` before the call. Keep explicit nulls.

### Violation message template

Both criterion modes require a non-empty `violation_message` template. The template explains what failed and
how to correct it. Fill direct subject keys, nested mapping paths, `{subject.<path>}`, and
`{parameters.<name>}` by looking up JSON values. Use `{{` and `}}` for literal braces. Render explicit
JSON null as `null`. Reject missing fields, undeclared parameters, invalid placeholders, and empty output.
Reject expression evaluation, method calls, and dunder or Python attribute access. Validate rendering on every
`NON_COMPLIANT` synthetic test and live trial result.

## 4. Embedded Synthetic Unit Tests (`test_cases`)

Mandatory for every control (executed and required to pass even when `trial_attempts == 0`):

- **`completeness_tests`**
  - Each case declares a `description`, an `evidence` name, a simulated `context: {data, arguments, response}`,
    and a boolean `expected_complete`. The context uses the same shape as the live completeness evaluator.
  - Include a complete and an incomplete case for each evidence declaration. Compare whether the expression
    returns strict boolean `true` with `expected_complete`.
- **`selection_tests`**:
  - Fields: `description`, `mock_evidence`, optional `parameters`, and either `expected_outcome: "NOT_APPLICABLE"` or
    `expected_subjects` (list of valid `Subject` dicts with non-whitespace `id`/`descriptive_id` and unique `id`s).
  - Must include at least 1 populated case and 1 `NOT_APPLICABLE` case.
  - Single selected JSON object `{...}` normalizes to `[{...}]` before comparing; duplicate `id`s fail with
    `DUPLICATE_SUBJECT_ID`.
- **`criterion_tests`**:
  - Fields: `description`, `subject` (valid `Subject` dict), optional `parameters`, `expected_state` (`"COMPLIANT"` or
    `"NON_COMPLIANT"`).
  - Must include at least 1 `"COMPLIANT"` and 1 `"NON_COMPLIANT"` case.
  - Runs CEL for `deterministic` and `SemanticCriterionSignature` (with `{{parameters.<name>}}` substitution) for
    `llm`.
- **Unit-Test Parameter Priority**:
  `1. test_case.parameters` -> `2. parameter.default` -> `3. parameter.construction_value`.

## 5. Selection & Criterion Output Rules

- **Selection Outcomes**:
  - `exists=false` (no result) or `[]` -> control `outcome: "NOT_APPLICABLE"`, criterion skipped.
  - Explicit root `null` (`exists=true, value=null`) or root scalar -> control `outcome: "ERROR"`, criterion skipped.
  - Single object `{...}` -> normalized to `[{...}]`.
- **Subject Validation & Duplicate ID Guard**:
  - Every subject requires non-empty, non-whitespace string `id` and `descriptive_id` (`len(s.strip()) > 0`).
  - Unique valid `id`s run `criterion`.
  - Invalid objects (`INVALID_SUBJECT`) and duplicate `id`s (`DUPLICATE_SUBJECT_ID` with `subject_id` and
    `selection_index`) skip `criterion`, record errors in `ControlResult.errors`, and set control `outcome: "ERROR"`.
- **Criterion Verdicts**:
  - Strict boolean `true` -> `COMPLIANT`, `false` -> `NON_COMPLIANT`.
  - Non-boolean, exception, or mismatched `subject_ref` -> `ERROR` (never coerced via truthiness).

## 6. Reference Evidence Fixtures & Live Completeness Examples

- **Hermetic Test Fixtures (`tests/fixtures/policy/`)**:
  - Use provider-neutral fixture tools `reference_prs` and `reference_issues` with `complete_when: "data.complete =
    true"`.
  - Canonical PRs: `101` (`Approved` issue -> `COMPLIANT`), `102` (`Pending` issue -> `NON_COMPLIANT`), `103` (no issue,
    `ticket_status: null` -> `NON_COMPLIANT`).
- **Live Completeness Conditions**
  - The demo configuration authorizes tools through `policy.evidence_tools`. The demo controls declare JSONata
    `complete_when` conditions based on the expected scope and tool contract.
    - GitHub `search_pull_requests`: Page 1, `items` array, `total_count >= 0`, `total_count = $count(items)`,
      `incomplete_results = false`.
    - GitHub `list_commits`: Page 1, explicit `perPage > 0`, `data` array, `$count(data) < arguments.perPage`.
    - Jira `jira_search`: Page 1, no `next_page_token`, and either exact nonnegative `total = $count(issues)` or
      documented cursor sentinel `total = -1` with `$count(issues) < arguments.limit`. A short array never overrides a
      contradictory nonnegative `total`.
