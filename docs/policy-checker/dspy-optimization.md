# DSPy Prompt Evaluation and GEPA Optimization Guide

This guide covers sample capture, offline evaluation, and `GEPA` prompt optimization for the **Policy Checker**
subsystem (`src/vatuta/policy/`). RAG (`src/vatuta/rag/`) and ingestion sources (`src/vatuta/sources/`) are out of scope.

## 1. Signatures and Composable Modules

All 11 Policy Checker signatures are invoked through `run_signature()` in
`src/vatuta/policy/llm_runner.py` and resolved by `PolicyProgramRegistry` (`src/vatuta/policy/programs.py`):

| Flow | Stage | Signature | Composable Loop Module |
| --- | --- | --- | --- |
| `create` | `decomposition` | `PolicyDecompositionSignature` | — |
| `create` | `policy_parameters` | `PolicyParametersSignature` | — |
| `create` | `tool_selection` | `RuleToolSelectionSignature` | — |
| `create` | `evidence_bindings` | `RuleEvidenceBindingsSignature` | — |
| `create` | `evidence_discovery` | `EvidenceDiscoverySignature` | `EvidenceDiscoveryModule` |
| `create` | `completeness_authoring` | `EvidenceCompletenessSignature` | — |
| `create` | `selection_authoring` | `RuleSelectionSignature` | — |
| `create` | `criterion_authoring` | `RuleCriterionSignature` | — |
| `execute` | `criterion` (`mode: llm`) | `SemanticCriterionSignature` | — |
| `check` | `check_rule_selection` | `PolicyCheckRuleSelectionSignature` | `GuidedRuleSelectionModule` |
| `check` | `check_parameter_extraction` | `PolicyCheckParameterExtractionSignature` | — |

## 2. Capturing Evaluation Samples

1. Enable unredacted sample logging and optional evaluation snapshots in a local config (never in production):

   ```yaml
   policy:
     redact_prompt_samples: false
     capture_eval_dir: "logs/policy_eval_snapshots"
   ```

   `redact_secrets()` remains active on both traces and snapshots so credentials and tokens are never stored.
2. Run `vatuta policy create`, `execute`, or `check`. Each `llm_calls` entry records `call_id`, `prompt_version`,
   `demo_count`, and downstream `validation` (`{passed, error_code?, detail?}`).
3. Extract records (and optionally mine verified self-repair trajectories) to JSONL:

   ```bash
   poetry run python -m evals.policy.extract_samples \
     --traces logs/policy_demo --snapshots logs/policy_eval_snapshots \
     --output /tmp/extracted --mine-repairs /tmp/mined_repairs
   ```

   `--mine-repairs` pairs `(attempt 1 failed with feedback="" -> verified attempt k)` trajectories from successful
   invocations into `evals/policy/datasets/`-compatible JSONL records tagged with `"gold_source":
   "self_repair_verified"` (silver data proving `pass@1` failure + formal DSL correctness; promote to
   `"human_curated"` after a quick business-semantics check). Filter by provenance in `optimize.py` with
   `--gold-source all | human_curated | self_repair_verified`.

4. Curate `gold` labels and split into `train` / `val`:
   - `extract_samples.py` outputs `{inputs, response, validation, snapshot}` without inventing `gold` expectations.
   - Prioritize failed samples (`validation.passed: false`) to turn real bugs into regression cases.
   - Convert selected rows into `evals/policy/datasets/<Signature>.jsonl` using `{"split": "train" | "val", "inputs":
     {...}, "gold": {...}}`:
     - Populate deterministic replay fixtures from `snapshot` (`live_schemas` from `tool_metadata`, `mock_evidence`
       from `evidence`).
     - Add signature-specific expectations: `expected_rule_count` (`PolicyDecompositionSignature`),
       `expected_parameters` (`PolicyParametersSignature`), `expected_tools` (`RuleToolSelectionSignature` and
       `RuleEvidenceBindingsSignature`), `gold_completeness_cases` (`EvidenceCompletenessSignature`),
       `gold_selection_cases` (`RuleSelectionSignature`), `gold_subjects` (`RuleCriterionSignature`),
       `expected_verdict` (`SemanticCriterionSignature`), `expected_control_ids` (`PolicyCheckRuleSelectionSignature`),
       or `expected_values` (`PolicyCheckParameterExtractionSignature`).
   - Keep `train` and `val` multi-domain and synthetic/curated. Reserve end-to-end demo repositories (such as
     `vatuta-payments-demo`) strictly for final holdout testing to avoid overfitting.

### Inventory of `gold` Parameters by Signature

| Signature | Automatic (`snapshot` / trace) | Human-Curated | Meaning of Each `gold` Field |
| --- | --- | --- | --- |
| `PolicyDecompositionSignature` | — | `expected_rule_count` | Expected number of atomic normative rules extracted from `policy_text`. |
| `PolicyParametersSignature` | `tools` | `expected_parameters` | `tools`: allowed `server -> [tool]` map; `expected_parameters`: list of atomic parameter names. |
| `RuleToolSelectionSignature` | `tools` | `expected_tools` | `tools`: allowed `server -> [tool]` map; `expected_tools`: `["<server>.<tool>"]` list. |
| `RuleEvidenceBindingsSignature` | `tools`, `live_schemas` | `expected_tools` | `tools`: allowed `server -> [tool]` map; `live_schemas`: MCP `inputSchema` map; `expected_tools`: `["<server>.<tool>"]` list. |
| `EvidenceDiscoverySignature` | `mock_evidence` | — | `mock_evidence`: normalized evidence payload dict used to run `run_discovery_query()` offline. |
| `EvidenceCompletenessSignature` | `evidence` | `gold_completeness_cases` | `evidence`: draft list; `gold_completeness_cases`: list of `{description, evidence, data, arguments, response, expected_complete}`. |
| `RuleSelectionSignature` | — | `gold_selection_cases` | `gold_selection_cases`: list of `{description, mock_evidence, parameters?, expected_count, required_fields?}`. |
| `RuleCriterionSignature` | — | `gold_subjects` | `gold_subjects`: list of `{description, subject, parameters?, expected_state}` (`COMPLIANT` or `NON_COMPLIANT`). |
| `SemanticCriterionSignature` | — | `expected_verdict` | Strict boolean (`true` / `false`) expected for the projected `subject` and `condition`. |
| `PolicyCheckRuleSelectionSignature` | — | `expected_control_ids` | List of `control.id` strings that should be confirmed for `prompt`. |
| `PolicyCheckParameterExtractionSignature` | — | `expected_values` | Exact `{param: value}` map explicitly present in `prompt` (must omit absent values). |

### Detailed `gold` Parameter Schemas & Examples

- **`expected_rule_count`** (`int`): Positive integer count of atomic obligations expected in `rules`.

  ```json
  {"expected_rule_count": 2}
  ```

- **`tools`** (`dict[str, list[str]]`), **`live_schemas`** (`dict[str, dict]`), **`expected_tools`** (`list[str]`):
  `tools` lists authorized tools per server; `live_schemas` maps `"<server>.<tool>"` (or `"<tool>"`) to its MCP
  JSON Schema `inputSchema`; `expected_tools` lists expected `"<server>.<tool>"` identifiers.

  ```json
  {
    "expected_tools": ["gitlab.list_merge_requests"],
    "live_schemas": {
      "gitlab.list_merge_requests": {
        "type": "object",
        "properties": {"project": {"type": "string"}},
        "required": ["project"]
      }
    }
  }
  ```

- **`mock_evidence`** (`dict[str, Any]`): Evidence map keyed by declared evidence `name` for `run_discovery_query()`.

  ```json
  {"mock_evidence": {"mrs": {"items": [{"iid": 10, "approvals": 1}]}}}
  ```

- **`evidence`** (`list[dict]`) & **`gold_completeness_cases`** (`list[dict]`): `evidence` holds `EvidenceDraft` dicts
  (`{name, server, tool, arguments}`); each completeness case has `{description, evidence, data, arguments, response,
  expected_complete}`. Include counterfactual cross-parameter cases (distinct from `construction_value`) so GEPA
  rejects `complete_when` expressions that hardcode trial owner/repo/project literals.

  ```json
  {
    "gold_completeness_cases": [
      {
        "description": "partial",
        "evidence": "mrs",
        "data": {"total": 5, "items": [{"iid": 10}]},
        "arguments": {"project": "acme/billing"},
        "response": {"isError": false},
        "expected_complete": false
      }
    ]
  }
  ```

- **`gold_selection_cases`** (`list[dict]`): List of `{description, mock_evidence, parameters?, expected_count,
  required_fields?}` verifying subject count and projected keys from `run_selection()`.

  ```json
  {
    "gold_selection_cases": [
      {
        "description": "open MR",
        "mock_evidence": {"mrs": {"items": [{"iid": 10, "state": "opened", "approvals": 1}]}},
        "expected_count": 1,
        "required_fields": ["id", "descriptive_id", "approvals"]
      }
    ]
  }
  ```

- **`gold_subjects`** (`list[dict]`): List of `{description, subject, parameters?, expected_state}` where `subject`
  includes `id`, `descriptive_id`, and projected fields, and `expected_state` is `"COMPLIANT"` or `"NON_COMPLIANT"`.

  ```json
  {
    "gold_subjects": [
      {
        "description": "unassigned",
        "subject": {"id": "ENG-2", "descriptive_id": "ENG-2", "assignee": null},
        "expected_state": "NON_COMPLIANT"
      }
    ]
  }
  ```

- **`expected_verdict`** (`bool`): Strict JSON boolean (`true` or `false`) for `SemanticCriterionSignature`.

  ```json
  {"expected_verdict": false}
  ```

- **`expected_control_ids`** (`list[str]`): Control `id` values that `GuidedRuleSelectionModule` must confirm.

  ```json
  {"expected_control_ids": ["gl-mr-approval"]}
  ```

- **`expected_values`** (`dict[str, Any]`): Exact parameter map explicitly stated in `prompt` (absent keys omitted).

  ```json
  {"expected_values": {"project": "acme/billing"}}
  ```

## 3. Baseline Evaluation, GEPA Optimization, and A/B Comparison

`evals/policy/metrics.py` implements `ScoreWithFeedback` metrics (`[0.0, 1.0]` plus actionable error feedback) reusing
the engine's deterministic validators (`_declarations`, `validation_error`, `evaluate_completeness`, `run_selection`,
`compile_cel`, `evaluate_cel`, and strict `subject_ref` correlation).

```bash
# 1. Measure baseline on val split
poetry run python -m evals.policy.optimize \
  --config pocs/policy_demo/vatuta.demo.yaml \
  --signature RuleCriterionSignature \
  --dataset evals/policy/datasets/RuleCriterionSignature.jsonl \
  --mode eval

# 2. Optimize instructions with GEPA (writes src/vatuta/policy/compiled/RuleCriterionSignature.json)
poetry run python -m evals.policy.optimize \
  --config pocs/policy_demo/vatuta.demo.yaml \
  --signature RuleCriterionSignature \
  --dataset evals/policy/datasets/RuleCriterionSignature.jsonl \
  --mode compile --auto light

# 3. Compare baseline vs. compiled artifact on val split
poetry run python -m evals.policy.optimize \
  --config pocs/policy_demo/vatuta.demo.yaml \
  --signature RuleCriterionSignature \
  --dataset evals/policy/datasets/RuleCriterionSignature.jsonl \
  --mode compare
```

### Summary of Metrics by Signature (`evals/policy/metrics.py`)

Each metric returns `ScoreWithFeedback(score in [0.0, 1.0], feedback)`:

| Signature | Metric Function | Score Breakdown & Deterministic Checks |
| --- | --- | --- |
| `PolicyDecompositionSignature` | `score_decomposition` | `_rule()` validity (`0.40`) + unique IDs (`0.10`) + `expected_rule_count` match (`0.50`). |
| `PolicyParametersSignature` | `score_policy_parameters` | `ParameterDeclaration` validity (`0.50`) + `expected_parameters` overlap (`0.50`). |
| `RuleToolSelectionSignature` | `score_rule_tool_selection` | Authorized pairs (`0.40`) + `expected_tools` F1 overlap (`0.60`). |
| `RuleEvidenceBindingsSignature` | `score_rule_evidence_bindings` | Binding/RE2 (`0.40`) + `live_schemas` (`0.40`) + `expected_tools` (`0.20`), capped at `0.40` on `construction_value` leaks. |
| `EvidenceDiscoverySignature` | `score_discovery` | Valid `run_discovery_query()` results (`0.40`) + `done=True` (`0.30`) + non-truncated (`0.30`). |
| `EvidenceCompletenessSignature` | `score_completeness` | `_final_evidence()` (`0.20`) + self (`0.40`) + `gold_completeness_cases` (`0.40`), capped at `0.40` on leaks. |
| `RuleSelectionSignature` | `score_selection` | Non-empty `selection` (`0.15`) + self (`0.35`) + `gold_selection_cases` (`0.50`), capped at `0.40` on leaks. |
| `RuleCriterionSignature` | `score_criterion` | Schema + `compile_cel()` (`0.40`) + self (`0.30`) + `gold_subjects` (`0.30`), capped at `0.40` on leaks. |
| `SemanticCriterionSignature` | `score_semantic_criterion` | Hard invariant (`subject_ref` match + strict `bool` -> else `0.0`); `expected_verdict` (`1.0` vs `0.3`). |
| `PolicyCheckRuleSelectionSignature` | `score_guided_rule_selection` | `done=True` + F1 score over `expected_control_ids`. |
| `PolicyCheckParameterExtractionSignature` | `score_parameter_extraction` | Dict type (`0.25`) + `expected_values` exact match (`0.75`) minus `0.15` per hallucinated key. |

## 4. Promotion & Security Checklist

- Verify `baseline` vs. `compiled` A/B score improves without inflating token usage or latency.
- Inspect the generated JSON in `src/vatuta/policy/compiled/` and confirm `demos` contains no untrusted third-party text.
- Run `poetry run pytest tests/policy tests/client/test_policy.py` (including system/user separation tests).

For a complete worked example with live MCP traces, `--mine-repairs` dataset curation, and `GEPA` A/B results, see
[pocs/policy_demo/dspy-optimization-case-study.md](../../pocs/policy_demo/dspy-optimization-case-study.md).

## 5. Future Work (Compiler-Guided Self-Repair & Trajectory Mining)

1. **Static AST Compiler Introspection (`src/vatuta/policy/expressions.py`)**: Validate JSONata AST function calls against
   the live `jsonata-python` symbol table, enforce `allowed_roots` (`{evidence, parameters}` vs. `{data, arguments,
   response}`), and surface exact token/position diagnostics.
2. **Self-Supervised Repair Memory**: Persist verified `(failed attempt -> passing repair)` lessons automatically
   across runs without human labels so models improve across consecutive rules without prior `GEPA` compilation.
