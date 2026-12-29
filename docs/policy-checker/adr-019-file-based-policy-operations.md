# ADR-019: Stateless Policy Service, Step-by-Step Creation & Check LLM Flows

**Date**: 2026-10-25
**Updated**: 2026-11-11
**Status**: Accepted — stakeholder scope, UX, and creation/execution flows refinement
**Feature**: [Policy Validation Engine specification](../../specs/002-policy-checker/spec.md)

## Context

The earlier specification included review, publication, stable identity reconciliation, immutable revisions,
comparison, restoration, and configurable diagnostic expiry. Subsequent UX and LLM-flow reviews on 2026-11-04
decoupled the core policy service (the future MCP interface) from any file system or control repository, moved local
YAML file storage, filtering, projection, and parameter merging to the Vatuta client, and established structured,
scalable LLM flows for control creation and prompt-based policy checking.

## Decision

Expose a stateless `PolicyService` class using JSON-serializable Pydantic v2 models that map 1:1 to two MCP domain
tools (`policy_create` and `policy_execute`) plus trace resource reads (`read_trace`), while the Vatuta client manages
local YAML control files, a client-side filtering/projection tool, direct CLI subcommands, and a guided 2-step
prompt-driven `vatuta policy check "<prompt>"` pipeline.

- **Stateless `PolicyService` (MCP-ready boundary, no `policy serve` in this increment)**:
  - The Vatuta client invokes `PolicyService` directly; wrapping it with `FastMCP` (`vatuta policy serve`) is deferred
    to the next increment.
  - `PolicyService` manages no control directory, `--root`, file selectors, or rule repository.
  - `PolicyService.create` (`policy_create`) accepts required `policy_text`, optional provenance identifier
    `policy_id`, optional descriptive `construction_context`, optional `tags: list[str]`, and optional nonnegative
    `trial_attempts`. The CLI can read a UTF-8 plain-text/Markdown file and supply its contents through the same
    request.
  - `ControlDefinition` includes `tags: list[str]` and `test_cases: ControlTestCases` with
    completeness, selection, and criterion tests.
  - `PolicyService.create` returns `{invocation_id, controls: list[ControlDefinition], errors}` with structured
    `ControlDefinition` objects directly. The client may serialize each control to `<id>.yaml` in
    `policy.controls_directory` (or `--output-dir`); managing that directory is not the service's responsibility.
    Saving rejects existing target files with `CONTROL_FILE_EXISTS`/exit `1`, preserving existing contents. Check all
    destinations before publishing; no overwrite option or automatic renaming is introduced.
  - `PolicyService.execute` (`policy_execute`) accepts `{controls: list[ControlDefinition], parameters, result_filter}`
    with inline structured `ControlDefinition` objects (requiring unique `id` values within the invocation) and returns
    `{invocation_id, results: list[ControlResult], errors}`. `ControlResult` and `ErrorDetail` identify controls by
    `control_id` without `control_file`. Every `ControlResult` also includes `source` and its effective resolved
    `parameters`, including error/inapplicable results under both filters. Trace-only attribution is insufficient.
  - Remove `policy_parameters` as a service/MCP operation.
- **Step-by-Step Creation LLM Flow & Embedded Unit Tests**:
  - **Step 0 (Pre-flight & Tool Catalog)**: Use exact tool names from local `policy.evidence_tools`.
  - **Step 1 (Policy Decomposition)**: Decompose `policy_text` into atomic normative rules (failing with
    `NO_NORMATIVE_RULES` when zero normative rules are extracted). Assign each control a deterministic kebab-case `id`
    (`f"{policy_id}-{rule_id}"`, or `rule_id` if already prefixed with `f"{policy_id}-"`).
  - **Step 2 (Preliminary Policy Parameters)**: Run `PolicyParametersSignature` once to propose a seed catalog of
    atomic parameters (never templates; restrictive RE2 `pattern` regex on string identifiers). Extra unused candidates
    are allowed and pruned deterministically in Step 4.
  - **Step 3 (Per-Rule Construction with Fail-Fast)**:
    1. **Tool Selection (`RuleToolSelectionSignature`)**: Choose authorized `(server, tool)` pairs for the rule. When
       `trial_attempts > 0`, connect lazily to only those servers and fetch/cache `list_tools()` metadata solely for
       the selected tools.
    2. **Evidence Bindings (`RuleEvidenceBindingsSignature`)**: Build `evidence[].arguments` using `literal`,
       `parameter`, or safe `{param}` `template` bindings against the live `inputSchema`. Interpolated string
       parameters require a restrictive, non-wildcard RE2 `pattern` (or `enum` / `const`). Optional atomic
       `new_parameters` are staged locally and committed to the working catalog only when the rule succeeds.
    3. **Evidence Retrieval, Exploration & Authoring**: Verify required trial values before calling `call_tool`, fetch
       cached evidence once in memory, run bounded exploratory JSONata queries (`policy.discovery_max_queries`,
       `policy.discovery_max_output_bytes`), author `complete_when`, trace paths, `selection`, `criterion`, and
       mandatory embedded unit tests, and run live trials.
    4. **Full-Context Retry & Fail-Fast**: When `trial_attempts > 1` and Step 3 fails, discard tentative additions and
       retry the rule from Step 3.1 with feedback and cached metadata/evidence.
  - **Step 4 (Deterministic Pruning)**: Remove from each `ControlDefinition.parameters` and `test_cases.*.parameters`
    any parameter not referenced in `evidence`, `selection`, or `criterion`. Offline GEPA prompt compilation is governed
    by [ADR-020](adr-020-dspy-prompt-optimization.md).
- **Client-Side Local Controls, Filtering/Projection Tool, Guided 2-Step Check Flow, and Execution Semantics**:
  - The client stores and reads YAML control files in configurable `policy.controls_directory` (default
    `data/controls`, overridable via `--controls-dir`).
  - The client provides a local filtering and projection function/tool (`ClientControlQuery`) supporting criteria
    (`ids`, `policy_ids`, `rule_ids`, `tags`, `evaluation_mode`, `evidence_server`, `evidence_tool`, `parameter_names`,
    `text_query`, `files`, `glob`). Apply path selectors before YAML validation and fail with `INVALID_CONTROL_FILE`
    for malformed candidates. Combine fields with **AND** and list values with **OR**. Project requested attributes,
    including `["full"]`, and compute merged parameters when `include_merged_parameters=True` (the default).
  - In `vatuta policy check "<prompt>"`, the client executes a **guided 2-step LLM pipeline** associated with the same
    execution `invocation_id` trace (`vatuta://traces/policy/execution/{invocation_id}`):
    An internal context allocates this ID before Step 1 and is shared with execution without new public request fields.
    A failure before execution returns `{invocation_id, results: [], errors}` and attempts to retain the same trace.
    1. **Iterative Rule Selection**: The LLM queries `ClientControlQuery` with lightweight projection (`["id",
       "description", "tags", "source"]`, `include_merged_parameters=False`, bounded by configurable
       `policy.check_max_filter_queries`, default `3`, and `policy.check_max_output_bytes`, default `4096` bytes,
       exiting early when `done=True`) and confirms a list of relative paths and control IDs. If the budget ends
       without confirmation, return `CONTROL_SELECTION_INCOMPLETE`. A confirmed empty list returns `NO_CONTROLS_MATCHED`.
       Reload only the selected paths and verify their IDs before computing merged parameters.
    2. **Parameter Deduction**: Skipped when `merged_parameters` is empty (`parameters={}`); otherwise a dedicated DSPy
       signature receives the user's prompt and `merged_parameters` and extracts explicit parameter values from the
       prompt before invoking `PolicyService.execute` under the same `invocation_id`.
  - During `PolicyService.execute`:
    - `Stage E0` (pre-flight) validates nonempty unique `controls` and declared shared parameters (`value_schema` and
      required parameter presence), allowing extra unused keys in `request.parameters` and passing each control only its
      own declared parameters.
    - `Stages E1–E4` (per control) keep started `MCPServer` containers alive across controls, cache valid evidence in
      memory by exact `(server, tool, resolved_arguments)`, fast-fail a control on its first failed evidence item,
      evaluate unique-ID valid subjects while reporting duplicate `id`s as `DUPLICATE_SUBJECT_ID` without criterion
      evaluation (`outcome="ERROR"`), evaluate `mode: llm` 1 subject per call with `{{parameters.<name>}}` template
      substitution in `condition`, and retain only `NON_COMPLIANT` subjects in `ControlResult.subjects` when
      `result_filter="violations"` while preserving all errors in `ControlResult.errors`.
- **Diagnostics and Trace Resource URIs**:
  - Preserve diagnostic traces in the log directory, including model interactions and required redaction. Remove
    retention configuration and automatic age-based cleanup. Traces remain until explicitly deleted and do not create
    a policy history service.
  - Clients derive trace resource URIs from the invoked operation and returned `invocation_id`, using the templates in
    [the operation contract](../../specs/002-policy-checker/contracts/operations.md#diagnostic-trace-resources).
  - On execution trace-write failure, preserve calculated results, append global `TRACE_WRITE_FAILED` at stage `trace`,
    and return CLI exit `1`. This diagnostic error does not change subject states or control outcomes.
- **Standalone Optional Demo**:
  - Supply a complete configuration template with required general sections, explicit LLM bindings, the evidence tool catalog,
    and control/trace paths. Reproduction does not depend on a personal configuration or implicit YAML merging.
    Document placeholders and keep credentials in `.env`; demo execution remains outside production and CI.

## Retained Contracts

The independent-evidence, response-conversion, completeness, subject-selection, boolean-result, filtering, and
singleton semantic-evaluation contracts remain. Technical failures are errors, never automatic violations. Results
remain per
subject and per control, without an overall policy compliance percentage.

Configured source permissions, read-only external access, privacy, and provenance remain required. Execution records
which control definitions and inputs were used without requiring a policy revision or cross-generation identity.

## Supersession

This decision and the current specification take precedence over incompatible earlier text.

| Record | Current applicability |
| ------ | --------------------- |
| ADR-001, ADR-002, ADR-009 | Keep trials and complete-or-error behavior; add mandatory synthetic unit tests; remove publication/approval. |
| ADR-007 | Superseded: retain traces, with no retention configuration or automatic expiry. |
| ADR-008 | Keep UTF-8 text/Markdown support; inline policy text is also an accepted input. |
| ADR-010 | Versioning, document comparison hashes, and history are outside current scope. |
| ADR-011 | Keep creation/execution separation; remove maintenance and model-free-only execution. |
| ADR-012 | Keep YAML, MCP evidence, JSONata, and deterministic CEL; allow declared LLM criteria under ADR-018. |
| ADR-013, ADR-017 | Keep evidence and error contracts; stop on required MCP server unavailability with partial results. |
| ADR-014 | Subject-selection and result contracts remain applicable. |
| ADR-015 | Keep policy authority and complete creation; remove managed regeneration, review, and comparison. |
| ADR-016 | Superseded: no immutable revision, historical retrieval, comparison, or restoration workflow. |
| ADR-018 | Keep declared semantic evaluation; singleton calls replace batching; older lifecycle text is historical. |

Earlier interview answers are decision history, not a second current specification. Retired requirements FR-028
through FR-031 and FR-033 must not become implementation tasks. FR-016 and FR-020 were already absent. Existing
identifiers for retained responsibilities remain; new parameter, tag, client, and LLM-flow contracts use FR-038
through FR-047.

## Consequences

- `PolicyService` is completely stateless and file-system-free for controls, accepting and returning Pydantic
  `ControlDefinition` objects that map directly to future MCP tool schemas.
- Creation scales to large evidence responses via bounded JSONata exploration and produces controls with embedded,
  verified completeness, selection, and criterion tests.
- Shared parameters across rules of the same policy are consistently named via the incremental
  `SharedParameterCatalog`.
- `vatuta policy check "<prompt>"` uses a predictable 2-step LLM pipeline backed by the client's local
  filtering/projection and `include_merged_parameters` tool.

## Related Artifacts

See [design](design.md), [glossary](glossary.md), [interview](interview.md), and
[design inputs](../../specs/002-policy-checker/design-inputs.md).
