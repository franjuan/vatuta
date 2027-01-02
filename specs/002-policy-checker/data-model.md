# Policy Validation Engine: Data Model (Schematic)

**Date**: 2026-11-20
**Authority**: [spec.md](spec.md) | **YAML Format**: [contracts/control-format.md](contracts/control-format.md)

## General Modeling Rules

- **Framework**: Pydantic v2 with `extra='forbid'` and `Field(description=...)` for 1:1 MCP schema generation.
- **Types**: Pure JSON-serializable types (`str`, `int`, `float`, `bool`, `list`, `dict`, `Literal`, `Optional`). No
  `Path` objects inside `PolicyService` request or result models.
- **Code Layout**: One model class per file under `src/vatuta/policy/models/`.
- **Persistence**: Client saves each rule as one `<id>.yaml` file under `policy.controls_directory` (supporting nested
  subfolders). No database, server-side rule store, or policy revision entity.

## 1. ControlDefinition (`<id>.yaml`)

| Field | Type | Validation & Meaning |
| --- | --- | --- |
| `id` | `str` | Deterministic kebab-case slug `f"{policy_id}-{rule_id}"` (or `rule_id` if already prefixed). Unique per call. |
| `description` | `str` | Human-readable rule obligation. |
| `tags` | `list[str]` | Deduplicated non-empty tags (combines LLM-inferred tags + caller request `tags`). |
| `source` | `ControlSource` | `{policy: str, rule: str, excerpt: str}` provenance back to the policy text. |
| `parameters` | `dict[str, ParameterDeclaration]` | Map of parameter name -> declaration (`{}` allowed when no inputs needed). |
| `evidence` | `list[EvidenceDeclaration]` | Non-empty list of independent MCP tool calls with unique `name`s in the control. |
| `selection` | `str` | JSONata expression evaluated over `{evidence, parameters}`. |
| `criterion` | `DeterministicCriterion \| SemanticCriterion` | Discriminated by `mode` (`"deterministic"` or `"llm"`). |
| `test_cases` | `ControlTestCases` | Embedded `completeness_tests`, `selection_tests`, and `criterion_tests`. |
| `creation_check` | `CreationCheck` | `{trial: "skipped" \| "passed", criterion_executed: bool, outcome?: "NOT_APPLICABLE"}`. |

- **Client YAML Persistence Rules**:
  - Saved as `<id>.yaml` in `policy.controls_directory` or `--output-dir` (creating missing subfolders).
  - Safe YAML loader rejects duplicate keys, multiple documents, unsafe tags, and non-JSON types.
  - Pre-check all target `<id>.yaml` paths before writing any file: if any target exists, abort with
    `CONTROL_FILE_EXISTS` (Exit `1`) and write nothing. No overwrite mode or auto-renaming.

## 2. ControlTestCases

- **Completeness cases (`completeness_tests`)**
  - Fields are `description`, the `evidence` declaration name, a simulated JSONata `context` with `data`,
    `arguments`, and `response`, and boolean `expected_complete`.
  - Require complete and incomplete cases per declaration. Run them during creation with or without live trials.
    Compare whether the result is strict boolean `true` with `expected_complete`.

- **`SelectionTestCase`**:
  - `description: str`
  - `mock_evidence: dict[str, Any]` (keyed by declared evidence `name`)
  - `parameters: dict[str, Any] = {}`
  - `expected_outcome: Optional[Literal["NOT_APPLICABLE"]] = None`
  - `expected_subjects: Optional[list[dict[str, Any]]] = None`
  - **Rules**:
    - Exactly one of `expected_outcome` or `expected_subjects` must be set.
    - Single selected JSON object `{...}` normalizes to `[{...}]` before comparison.
    - Every subject in `expected_subjects` must have non-whitespace string `id` and `descriptive_id` (`len(s.strip()) >
      0`) and unique `id`s (duplicate `id`s fail with `DUPLICATE_SUBJECT_ID`).
- **`CriterionTestCase`**:
  - `description: str`
  - `subject: dict[str, Any]` (non-whitespace `id` and `descriptive_id`)
  - `parameters: dict[str, Any] = {}`
  - `expected_state: Literal["COMPLIANT", "NON_COMPLIANT"]`
  - **Rules**:
    - Evaluated with CEL for `mode: deterministic` and via `SemanticCriterionSignature` (LLM, after substituting
      `{{parameters.<name>}}` in `condition`) for `mode: llm`.
- **Execution & Parameter Priority**:
  - `ControlTestCases` requires at least 1 populated and 1 `NOT_APPLICABLE` `selection_tests` case, and at least 1
    `COMPLIANT` and 1 `NON_COMPLIANT` `criterion_tests` case.
  - Parameter resolution priority in unit tests:
    `1. test_case.parameters` -> `2. parameter.default` -> `3. parameter.construction_value`.
  - Mandatory during creation even when `trial_attempts == 0`.

## 3. ParameterDeclaration, SharedParameterCatalog & MergedParameter

| Field | Type | Validation & Meaning |
| --- | --- | --- |
| `description` | `str` | Parameter meaning for users and agents. |
| `required` | `bool` | Defaults to `true`. Set to `false` to allow omission when there is no default. |
| `value_schema` | `dict[str, Any]` | Self-contained JSON Schema 2020-12 (no network `$ref`). |
| `construction_value` | `Optional[Any]` | Trial value for creation only (optional when `trial_attempts == 0`). Never used as execution default. |
| `default` | `Optional[Any]` | Explicit execution default (presence tracked separately from `null`). |

- **Creation Rules (`SharedParameterCatalog`)**:
  - Declare minimum necessary parameters (`parameters: {}` is valid).
  - Pass `SharedParameterCatalog` (`dict[str, ParameterDeclaration]`) sequentially across rules `r_1..r_N`.
  - Two rules share a parameter name **only** when `value_schema`, `construction_value`, and `default` match; otherwise
    the rule adapts to the catalog or declares a distinct name.
  - Parameters already shared with earlier rules are **immutable** during Phase B and retries.
- **Execution & Merging Rules (`MergedParameter`)**:
  - Same-name parameters across selected controls share one invocation value.
  - Normalized `value_schema` values and any explicitly declared defaults must match across selected controls;
    incompatible values fail `PARAMETER_CONFLICT` (Exit `2`), even if an explicit invocation value is supplied.
    A missing default is not a conflict, and `construction_value` is ignored during merging and execution.
  - If any control requires the parameter without a default, `MergedParameter.required` is `true`, its `default` is
    omitted, and an explicit invocation value is required. Otherwise `required` is `false`, and `default` is included
    only when an eligible default exists. A declared `null` is a present value, not an absent default.
  - Execution resolution priority: `1. request.parameters[name]` -> `2. eligible merged default` (missing required ->
    `MISSING_PARAMETER`, schema mismatch -> `INVALID_PARAMETER_VALUE`, Exit `2`).
  - Leave an omitted optional parameter with no eligible default absent from the resolved parameter map.
  - Keep an explicit JSON null when the schema allows it. Serialize optional output fields by presence so an
    absent `default` is omitted and a declared `default: null` is written.
  - Extra keys in `request.parameters` not declared by any selected control are allowed at request level; each control
    receives only the parameters declared in its own `control.parameters`.

## 4. ClientControlQuery & ClientControlQueryResult

Operates over the hierarchical folder tree under `policy.controls_directory` (`--controls-dir`):

| Field | Type | Validation & Meaning |
| --- | --- | --- |
| `ids` | `Optional[list[str]]` | Exact `control.id` or glob/wildcard patterns on `control.id` (e.g., `change-mgmt-*`) (OR). |
| `policy_ids` | `Optional[list[str]]` | Match `source.policy` (OR). |
| `rule_ids` | `Optional[list[str]]` | Match `source.rule` (OR). |
| `tags` | `Optional[list[str]]` | Match controls containing any listed tag (OR). |
| `evaluation_mode` | `Optional[Literal["deterministic", "llm"]]` | Match `criterion.mode`. |
| `evidence_server` | `Optional[str]` | Match `evidence[].server`. |
| `evidence_tool` | `Optional[str]` | Match `evidence[].tool`. |
| `parameter_names` | `Optional[list[str]]` | Match controls declaring any listed parameter name (OR). |
| `text_query` | `Optional[str]` | Case-insensitive substring match in `description` or `source.excerpt`. |
| `files` | `Optional[list[str]]` | Specific `.yaml` file paths relative to or contained in `controls_directory` (OR). |
| `glob` | `Optional[str]` | Glob pattern (including `**`) matching relative paths (`team-a/**/*.yaml`) or bare filenames (`*github*.yaml`). |
| `projection` | `list[str]` | Default `["id", "description", "tags", "source", "parameters"]`, or `["full"]`. Always includes relative `file` in projected summary dicts. |
| `include_merged_parameters` | `bool` | Default `True`. Computes conflict-checked `merged_parameters` across matched controls. |

- **Query Rules**:
  - Distinct filter fields combine with **AND**; list values combine with **OR**.
  - Select candidate paths using `files` and `glob` before reading YAML. Intersect the path matches if both are set.
    Without either selector, all `.yaml` files under the root are candidates.
  - Validate containment and YAML for each candidate, then apply ID and metadata filters. Invalid candidate YAML
    returns `INVALID_CONTROL_FILE` (Exit `2`).
  - Different subfolders on disk may hold files with the same `control.id`, but if the active filter/selection matches
    two files with the same `control.id`, fail immediately with `DUPLICATE_CONTROL_ID` (Exit `2`).
  - `ClientControlQueryResult`: `{controls: list[dict[str, Any] | ControlDefinition], merged_parameters?:
    list[MergedParameter], errors: list[ErrorDetail]}`.

## 5. EvidenceDeclaration & Tool Catalog

- **`EvidenceDeclaration` (inside `ControlDefinition`)**:
  - `{name: str, server: str, tool: str, arguments: dict[str, ArgumentBinding]}`.
  - Each `ArgumentBinding` is exactly one of `{literal: <JSON>}`, `{parameter: <name>}`, or `{template: <str>}`.
    Interpolated string parameters must declare a restrictive, non-wildcard RE2 `pattern` (or `enum` / `const`).
  - Required `complete_when: str` is a JSONata expression over `{data, arguments, response}`.
  - Optional `trace_safe_text_paths: list[str]` lists the visible text values when non-empty.
  - Optional `trace_redact_paths: list[str]` lists values or subtrees to redact.
  - Both lists use RFC 6901 JSON Pointer, with explicit array indices and standard `~0` and `~1` escaping.
    The `*` segment is a literal key. Reject malformed pointers when validating the profile. A valid pointer
    with no target in a particular response has no effect.
  - Apply `trace_safe_text_paths` first, then `trace_redact_paths`. Redacting a subtree also hides any allowed
    values it contains. Credential and token redaction applies regardless of either list.
  - Empty or omitted lists retain evidence fields subject to credential and token redaction.
  - Only strict boolean `true` from `complete_when` proves completeness. The MCP command handles pagination for
    the requested scope. A partial response yields `EVIDENCE_INCOMPLETE`.
- **Tool catalog** — `policy.evidence_tools` maps configured server names to exact read-only tool names.
  Both this catalog and the server's `allowed_tools` must authorize the call. Live `inputSchema` validates the
  resolved MCP arguments.

## 6. Criterion (`DeterministicCriterion` vs `SemanticCriterion`)

- **`DeterministicCriterion`**:
  - `{mode: "deterministic", expression: str, violation_message: str}` (CEL over `{subject, parameters}`).
- **`SemanticCriterion`**:
  - `{mode: "llm", condition: str, deterministic_insufficiency: str, subject_paths: list[str], violation_message: str}`.
  - `subject_paths` is a required, non-empty list of distinct non-root RFC 6901 pointers relative to the subject.
    Use explicit array indices and standard escapes. A pointer selects a JSON value. Select a subtree only when
    the criterion needs it. Apply the same projection in synthetic tests, live trials, and runtime.
  - Build `subject` as a JSON map keyed by the declared pointers. An absent target yields subject-level
    `ERROR` before the LLM call. Record `MISSING_SUBJECT_PATH` with stage `criterion`, `subject_id`, and a message
    containing the pointer. Keep explicit JSON `null`.
  - Substitute `{{parameters.<name>}}` deterministically. Pass the rendered condition, `subject_ref`, and projected
    `subject` as separate input fields. Validate a matching token and strict boolean verdict.
  - Use the original validated subject for deterministic violation message rendering.

## 7. Service Requests, Results & Traces (`PolicyService`)

- **`PolicyCreateRequest`**: `{policy_text: str, policy_id?: str, construction_context: str = "", tags: list[str] = [],
  trial_attempts?: int}`.
- **`PolicyCreateResult`**: `{invocation_id: str, controls: list[ControlDefinition], errors: list[ErrorDetail]}`.
- **`PolicyExecuteRequest`**: `{controls: list[ControlDefinition], parameters: dict[str, Any] = {}, result_filter:
  Literal["violations", "all"] = "violations"}`.
- **`PolicyExecuteResult`**: `{invocation_id: str, results: list[ControlResult], errors: list[ErrorDetail]}`.
- **`ControlResult`**:
  - `{control_id: str, source: ControlSource, parameters: dict[str, Any], evaluation_mode: Literal["deterministic",
    "llm"], subjects: list[SubjectResult], errors: list[ErrorDetail], outcome?: Literal["ERROR", "NOT_APPLICABLE"]}`.
  - Always includes `source` and effective per-control `parameters` (even on `ERROR` or `NOT_APPLICABLE`).
- **`SubjectResult`**: `{id: str, descriptive_id: str, state, violation_message?: str}`. The states are `COMPLIANT`,
  `NON_COMPLIANT`, and `ERROR`. Include the rendered `violation_message` only for `NON_COMPLIANT`. A render failure
  sets the subject and control to `ERROR` and adds `VIOLATION_MESSAGE_RENDER_ERROR` to `ControlResult.errors`.
- **`ErrorDetail`**: `{code: str, stage: str, message: str, control_id?: str, parameter?: str, subject_id?: str,
  descriptive_id?: str, selection_index?: int}`.
  A client `CONTROL_FILE_WRITE_FAILED` error also has `unsaved_paths: list[str]` relative to the output directory.
- **`InvocationTrace`**: Sanitized JSON trace read via `PolicyService.read_trace(uri)`.
- **Internal invocation context**: Carries the unique `invocation_id` and stage records for one invocation.
  The outer operation entry point initializes it before validating operation inputs and passes it to delegated
  handlers and service calls. Guided `check` reuses it for internal queries and execution. Standalone `query`
  uses it for diagnostics. The context stays outside the public request schema.

## 8. Processing State Transitions (Schematic)

### A. Creation Flow (`PolicyService.create`)

1. **Step 0 (Pre-flight & Local Tool Catalog)**: Validate `policy_text` and build the local `policy.evidence_tools`
   catalog without connecting to MCP.
2. **Step 1 (Decomposition)**: Split policy into atomic rules (`NO_NORMATIVE_RULES` if zero); assign slug `id`s.
3. **Step 2 (Preliminary Policy Parameters)**: Run `PolicyParametersSignature` once to propose a seed catalog of
   atomic parameters (extra candidates allowed).
4. **Step 3 (Per-Rule Construction `r_1..r_N`, Fail-Fast)**:
   - **3.1 (`RuleToolSelectionSignature`)**: Choose authorized `(server, tool)` pairs for rule `r_i`.
   - **Selective Schema Lookup (`trial_attempts > 0`)**: Fetch/reuse live MCP `list_tools()` metadata solely for the
     tools selected in 3.1 (`{}` when `trial_attempts == 0`).
   - **3.2 (`RuleEvidenceBindingsSignature`)**: Build `evidence[].arguments` (`literal`, `parameter`, or `template`)
     and optional atomic `new_parameters`. Stage additions locally; commit to the working catalog only when `r_i`
     succeeds. Collect missing trial values before calling `call_tool`.
   - **3.3 (Evidence Retrieval & Authoring)**: Fetch cached MCP samples (when `trial_attempts > 0`), run bounded
     JSONata discovery (max 5 queries, 4096 bytes), author completeness/selection/criterion + mandatory synthetic
     tests, and run live trials. When `trial_attempts > 1`, retry failed rules from 3.1 with cached metadata/evidence.
5. **Step 4 (Deterministic Pruning)**: Remove parameters not referenced in `evidence`, `selection`, or `criterion`
   from each `ControlDefinition.parameters` and `test_cases.*.parameters`.

### B. Guided Check Flow (`vatuta policy check "<prompt>"`)

1. **Use Invocation Context**: Start Step 1 with the `invocation_id` allocated at the command entry point.
2. **Step 1 (`check_rule_selection`)**: The model queries `ClientControlQuery` (default 3 queries, 4096 bytes per
   response). For this invocation, retain the complete `{file: str, id: str}` pairs shown in query responses.
   - `file` is the path relative to `controls_directory` returned by the query. `id` is the corresponding control ID.
   - The model confirms `selected_controls: list[{file: str, id: str}]` with `done=True`. No confirmation returns
     `CONTROL_SELECTION_INCOMPLETE` (Exit `1`). A confirmed empty list returns `NO_CONTROLS_MATCHED` (Exit `2`).
3. **Deterministic Load**: Reuse the local loader on exactly the confirmed paths. Keep the path associated with its
   parsed control until verifying the pair against query history and the current file ID. An unknown pair or ID mismatch
   returns `INVALID_CONTROL_SELECTION` (Exit `1`). Check the verified selection for duplicate IDs and compute
   `merged_parameters` only after verification. Send the full controls inline for execution.
4. **Step 2 (`check_parameter_extraction`)**: Skip if `merged_parameters == []`; else extract explicit prompt values.
5. **Step 3**: Call `PolicyService.execute` under the same `invocation_id`.

A selection failure returns empty results and the pre-execution trace ID. It skips Step 2 and Step 3.

### C. Execution Flow (`PolicyService.execute`)

1. **Stage E0 (Whole-Request Pre-Flight)**: Check non-empty unique `controls`, shared parameter compatibility, required
   parameters present (`MISSING_PARAMETER`), and `value_schema` validation (`INVALID_PARAMETER_VALUE`).
2. **Stage E1 (Per-Control Evidence)**: Reuse started MCP containers and exact `(server, tool, resolved_arguments)`
   response cache across controls. Check authorization, live `inputSchema`, and response JSON. Evaluate
   `complete_when` for each declaration, including cache hits. Fail the affected control on a tool response
   or validation error. On required server unavailability, stop work and
   send completed results and global `MCP_SERVER_UNAVAILABLE` to E4.
3. **Stage E2 (Per-Control Selection)**: Run JSONata in existence envelope. Empty -> `NOT_APPLICABLE`; root `null` ->
   `ERROR`. Validate non-whitespace `id`/`descriptive_id`. Unique valid `id`s proceed to Stage E3; `INVALID_SUBJECT` and
   `DUPLICATE_SUBJECT_ID` skip Stage E3, record errors, and set control `outcome="ERROR"`.
4. **Stage E3 (Per-Subject Criterion)**: Run CEL (`deterministic`) or singleton LLM (`llm` with `{{parameters.<name>}}`
   substitution).
5. **Stage E4 (Filtering & Trace)**: Keep only `NON_COMPLIANT` in `subjects` when `result_filter="violations"` (or all
   when `"all"`); always keep all `errors`. Attempt trace persistence, including for inline execution and failures.
   On write failure append global `TRACE_WRITE_FAILED` and exit `1` while preserving results and earlier errors.

## 9. PolicyConfig (`~/.config/vatuta/config.yaml` / `config/vatuta.yaml`)

- `controls_directory: Optional[str] = None` (defaults to `./.vatuta/controls`, legacy `./data/controls`, or
  `~/.local/share/vatuta/controls`)
- `creation_backend: Optional[str] = None` (defaults to generator binding)
- `evaluation_backend: Optional[str] = None` (defaults to generator binding)
- `trial_attempts: int = 1`
- `discovery_max_queries: int = 5`
- `discovery_max_output_bytes: int = 4096`
- `check_max_filter_queries: int = 3`
- `check_max_output_bytes: int = 4096`
- `trace_directory: Optional[str] = None` (defaults to `./.vatuta/traces`, legacy `./logs/policy`, or
  `~/.local/state/vatuta/traces`)
- `evidence_tools: dict[str, list[str]] = {}`
- `redact_prompt_samples: bool = True`
- `compiled_prompts_dir: Optional[str] = None`
- `capture_eval_dir: Optional[str] = None`
