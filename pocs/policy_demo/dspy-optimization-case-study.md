# DSPy Optimization Case Study: Policy Checker (`policy_demo`)

This case study documents the end-to-end evaluation and `GEPA` prompt optimization of Vatuta's **Policy Checker**
subsystem (`src/policy/`) using the temporary `pocs/policy_demo` benchmark (`openai/gpt-6-luna` against live GitHub
and Jira Cloud MCP servers).

## 1. Architecture Overview (11 DSPy Signatures)

The authoring, execution, and guided-check pipelines use 11 single-responsibility DSPy signatures invoked through
`run_signature()` (`src/policy/llm_runner.py`) and resolved by `PolicyProgramRegistry` (`src/policy/programs.py`):

- **Creation (`create`)**: `PolicyDecompositionSignature` -> `PolicyParametersSignature` ->
  `RuleToolSelectionSignature` -> selective `inspect_tools()` -> `RuleEvidenceBindingsSignature` (with RE2-guarded
  `{param}` templates) -> `EvidenceDiscoverySignature` -> `EvidenceCompletenessSignature` ->
  `RuleSelectionSignature` -> `RuleCriterionSignature` -> deterministic pruning of unused parameters.
- **Execution (`execute`)**: `SemanticCriterionSignature` (singleton subject evaluation with `subject_ref` correlation).
- **Guided Check (`check`)**: `PolicyCheckRuleSelectionSignature` -> `PolicyCheckParameterExtractionSignature`.

## 2. Rule-by-Rule Baseline Execution Diary

### Rule 1 — Active Jira Traceability for Pull Requests

- **Creation (`f8efe9fa0abf4d27bf9b453e1cfa0341`)**: Decomposed into 2 atomic controls
  (`change-governance-demo-pr-trace-1` and `change-governance-demo-pr-trace-2`), both deterministic with shared
  parameters `["github_owner", "github_repo", "jira_project"]`, `trial: "passed"`, `criterion_executed: true`.
- **Execution (`abaf29ba259845d5ad00e7dfe2aac90e`)**:
  - `pr-trace-1`: PR `#1` `COMPLIANT`, PR `#2` `COMPLIANT` (has key `PAY-3`), PR `#3` `NON_COMPLIANT`, PR `#4` (draft)
    excluded.
  - `pr-trace-2`: PR `#1` (`PAY-2` `In Review`) `COMPLIANT`, PR `#2` (`PAY-3` `Backlog`) `NON_COMPLIANT`, PR `#3`
    (unlinked) `NON_COMPLIANT`, PR `#4` (draft) excluded.
- **Baseline issues discovered & fixed during Rule 1**:
  1. `PolicyChatAdapter` (`src/policy/llm_runner.py`): `openai/gpt-6-luna` emitted `[[ ## completed ##]]` without
     trailing space; normalized marker whitespace per line while keeping `use_json_adapter_fallback=False`.
  2. `EvidenceDiscoverySignature` & `EvidenceCompletenessSignature`: clarified JSONata root `evidence.<name>` vs.
     `{data, arguments, response}` and pagination sentinel (`total < 0` -> `$count(items) < limit`).
  3. `RuleSelectionSignature` & `JSONATA_REFERENCE`: added a shared `jsonata-python` + RE2 quick reference (after
     observing `/g` flag, `$some`/`$every`, singleton array unwrapping, and missing `evidence.` prefix on `gpt-6-luna`).
  4. `_referenced_control_parameters()` (`src/policy/creation.py`): fixed Step 4 pruning to retain parameters
     accessed through JSONata aliases (`$params := parameters`) and check `_missing_trials()` before `_run_trial()`.
  5. `PolicyParametersSignature`: clarified that fixed policy constants are not required runtime parameters without a
     `default`.

### Rule 2 — Main Branch Commit Ticket Attribution

- **Creation (`afcf676fab964efc8c25466d38f61ed6`)**: Generated
  `change-governance-demo-main-branch-commit-ticket-attribution` with parameters `["github_owner", "github_repo",
  "jira_project"]` and `trial: "passed"`, `criterion_executed: true`. Because `list_commits` only requested
  `["sha", "commit"]` (omitting `parents`), `RuleCriterionSignature` justified `mode: "llm"` with
  `subject_paths: ["/message"]` and `{{parameters.jira_project}}`.
- **Execution (`76f11a3b55834f1fab829066941d352a`)**:
  - `8c3e72c6...` (`hotfix: bump gateway read timeout to 15s`): `NON_COMPLIANT`
  - `5843468d...` (`PAY-4`): `COMPLIANT`
  - `8850aec0...` (`PAY-1`): `COMPLIANT`
- **Stage-local self-repair & verifier fixes discovered during Rule 2**:
  1. `_data_shape()` (`src/policy/authoring_verifier.py`): fixed `TypeError` on list-shaped MCP payloads
     (`github.list_commits`) and emitted explicit `$type(data)='array'` diagnostics.
  2. `_run_criterion_synthetic_tests()` (`src/policy/authoring_verifier.py`): called `evaluate_cel()` directly for
     deterministic criteria so `celpy` errors (such as unsupported `.split()`) reach `feedback` verbatim.
  3. `RuleCriterionSignature`: documented `cel-python` standard-library limits and `{{parameters.<name>}}`
     interpolation in `mode: "llm"`.

### Rule 3 — Actionable Rollback Plan for High-Priority Changes

- **Creation (`2fb406f30a09415f9c76dfed992411a0`)**: Generated
  `change-governance-demo-rollback-plan-high-priority-changes` (`mode: "llm"`, `subject_paths: ["/body"]`,
  `trial: "passed"`, `criterion_executed: true`). `RuleSelectionSignature` triggered a **live stage-local
  self-repair**: attempt 1 hit `INVALID_SUBJECT` due to `$reduce` over a 1-element `$filter` result, and attempt 2
  repaired it using `$append([], $filter(...))`.
- **Execution (`70a208c61b9144e2b93cebea4e437290`)**:
  - PR `#1` (`PAY-2`): `COMPLIANT`.
  - **Semantic baseline gap caught**: PR `#2` (`fix(PAY-3): ...`, `High` priority, `TBD` rollback plan) was
    omitted because `selection` only matched Jira keys in `$pr.body` rather than `$pr.title` + `$pr.body` — a
    purely semantic defect invisible to the compiler and reserved as a `gold_selection_cases` target for `GEPA`.

### Rule 4 — Postmortem Documentation on Critical Resolved Bugs

- **Creation (`bcbf3872c2944552a49a0c737ab9c5d4`)**: Generated
  `change-governance-demo-critical-resolved-bugs-postmortem` (`mode: "deterministic"`, pruned parameters
  `["jira_project"]`, `trial: "passed"`, `criterion_executed: false`, `outcome: "NOT_APPLICABLE"`).
- **Execution (`4383f325e7934dbdb8326e17b276020f`)**:
  - `outcome: "NOT_APPLICABLE"`, `subjects: []`, `errors: []` (0 `Bug` + `Highest` + `Done` issues in Jira `PAY`;
    only the Jira MCP container was launched).

### Guided Check (`policy check`) & Unified Policy Creation

- **Unified `policy create` (`0538d7cdbece473184fc6bccd24a1fdc`)**: Creating all 4 rules together eliminated the
  cross-rule `PARAMETER_CONFLICT` seen when rules were created in isolation (`policy query` merged `github_owner`,
  `github_repo`, and `jira_project` cleanly). Rule 3 triggered a 3-attempt stage-local self-repair in
  `RuleSelectionSignature` (`[False, False, True]`).
- **Guided `policy check` (`f8e9649280de4b3181a19fed19afb89e`)**:
  - Initially failed (`25bcb91193d047d7b34b5ae149fb9429`) with `INVALID_CONTROL_SELECTION` because
    `PolicyCheckRuleSelectionSignature` did not document `ClientControlQuery` fields; after adding the allowed filter
    keys, `policy check` succeeded across all 4 rules (wasting 2 `text_query` attempts before falling back to `{}`),
    extracted `{"github_owner": "franjuan", "github_repo": "vatuta-payments-demo", "jira_project": "PAY"}`, and
    returned the exact expected verdicts (`pr-traceability`: PR `#1` `COMPLIANT`, PR `#2`/`#3` `NON_COMPLIANT`;
    `commit-attribution`: `PAY-1`/`PAY-4` `COMPLIANT`, `hotfix` `NON_COMPLIANT`; `rollback-plan`: PR `#1` `COMPLIANT`,
    PR `#2` `NON_COMPLIANT`; `postmortem`: `NOT_APPLICABLE`).

## 3. Sample Extraction, Automatic Repair Mining & Manual `gold` Curation

> [!WARNING]
> **Methodological Caveat (Overfitting & Generalization)**:
> In this walkthrough, samples extracted from `pocs/policy_demo` are placed directly into `train`/`val` datasets under
> `pocs/policy_demo/datasets/` solely to demonstrate the end-to-end workflow (`trace.json` -> `extract_samples.py` ->
> manual `gold` curation -> `GEPA` compilation) on one cohesive scenario. In production, `train` and `val` must be
> multi-domain and synthetic/curated, while target benchmarks such as `vatuta-payments-demo` must remain a strict
> untouched holdout to prevent **overfitting** and **loss of generalization**. For this reason, compiled artifacts from
> this case study stay isolated in `pocs/policy_demo/compiled/` rather than `src/policy/compiled/`.

### 3.1 Raw Extraction & Self-Repair Mining Conclusions

Running `extract_samples.py` with `--mine-repairs` across all construction and execution traces produced two separate
unmodified baseline directories for side-by-side comparison:

```bash
poetry run python -m evals.policy.extract_samples \
  --traces logs/policy_demo \
  --snapshots logs/policy_eval_snapshots \
  --output pocs/policy_demo/datasets/raw \
  --mine-repairs pocs/policy_demo/datasets/mined
```

- **Raw extracted samples (`pocs/policy_demo/datasets/raw/`)**: All 11 signatures were captured with full inputs,
  outputs, validation outcomes, and MCP snapshots (`PolicyDecompositionSignature`: 19, `PolicyParametersSignature`: 19,
  `RuleToolSelectionSignature`: 24, `RuleEvidenceBindingsSignature`: 24, `EvidenceDiscoverySignature`: 84,
  `EvidenceCompletenessSignature`: 26 with 3 failures, `RuleSelectionSignature`: 26 with 3 failures,
  `RuleCriterionSignature`: 25 with 5 failures, `PolicyCheckRuleSelectionSignature`: 5, `SemanticCriterionSignature`: 6,
  `PolicyCheckParameterExtractionSignature`: 1).
- **Bug caught during live mining (`evals/policy/mine_repairs.py`)**: Successful construction traces do not emit a
  `construction_result` stage (that stage is only recorded on errors). Fixing `_trace_succeeded()` to verify absence of
  errors rather than requiring a `construction_result` stage unlocked automatic mining.
- **Self-repaired trajectories mined (`pocs/policy_demo/datasets/mined/`)**: `RuleSelectionSignature` yielded **2**
  verified `(attempt 1 failed with feedback="" -> verified attempt k)` records tagged `gold_source:
  "self_repair_verified"`:
  1. Unified `policy.md` Rule 3 (`0538d7cd`, 3 attempts): `selection_tests[1]` failed `NOT_APPLICABLE` on attempt 1,
     repaired on attempt 3, and mined `expected_count: 2` (PR `#1` + PR `#2`) from the live snapshot.
  2. Isolated Rule 3 (`2fb406f3`, 2 attempts): attempt 1 failed `INVALID_SUBJECT` (`$reduce` over 1-element `$filter`),
     repaired on attempt 2, and mined `expected_count: 1` (PR `#1` only).
- **Empirical proof of Semantic Confirmation Bias (`silver` vs. `gold`)**: Record 2 (`2fb406f3`) passed all formal
  compiler and self-test checks despite missing PR `#2` (whose `PAY-3` key is in `title`, not `body`). Automatic
  mining faithfully records formal validity (`silver`), whereas a 10-second human review catches the missing business
  case (`expected_count: 1 -> 2`) when promoting the record to `human_curated` (`gold`).

### 3.2 Curated `train` / `val` Datasets (`pocs/policy_demo/datasets/<Signature>.jsonl`)

Raw (`raw/`) and mined (`mined/`) directories were left untouched so curated datasets can be diffed directly against
their uncurated sources. Curated files apply the following transformations:

1. **Deduplication & `pass@1` normalization**: Kept distinct inputs across Rules 1–4, unified `policy.md`, and
   `policy check`, resetting `feedback: ""` on retryable signatures so offline `GEPA` optimizes first-attempt success.
2. **Snapshot-grounded `gold` labels**: Populated `live_schemas`, `mock_evidence`, `gold_completeness_cases` (including
   Jira `total: -1` sentinel and truncated counterfactuals), `gold_selection_cases`, and `gold_subjects`.
3. **Human promotion of semantic edge cases**: Promoted `2fb406f3` in `RuleSelectionSignature.jsonl` (`split: "val"`,
   `gold_source: "human_curated"`, `expected_count: 2`) so baseline evaluation exposes the PR `#2` title-vs-body miss,
   and supplemented sparse `policy check` / injection splits from `evals/policy/datasets/`.

| Signature | Raw Rows | Mined Repairs | Curated Total (`train` / `val`) | Key `gold` Labels |
| --- | --- | --- | --- | --- |
| `PolicyDecompositionSignature` | 19 | — | 5 (`3` / `2`) | `expected_rule_count` (`1`, `2`, `4`) |
| `PolicyParametersSignature` | 19 | — | 5 (`3` / `2`) | `expected_parameters` (`github_owner`, `jira_project`, etc.) |
| `RuleToolSelectionSignature` | 24 | 0 | 7 (`3` / `4`) | `expected_tools` (`github.*`, `jira.jira_search`) |
| `RuleEvidenceBindingsSignature` | 24 | 0 | 7 (`3` / `4`) | `live_schemas` + `expected_tools` |
| `EvidenceDiscoverySignature` | 84 | 0 | 7 (`3` / `4`) | `mock_evidence` (live MCP snapshots) |
| `EvidenceCompletenessSignature` | 26 | 0 | 8 (`4` / `4`) | `gold_completeness_cases` (incl. `total: -1`) |
| `RuleSelectionSignature` | 26 | 2 | 9 (`4` / `5`) | `gold_selection_cases` (incl. PR `#1`+`#2` fix) |
| `RuleCriterionSignature` | 25 | 0 | 8 (`3` / `5`) | `gold_subjects` (`COMPLIANT` / `NON_COMPLIANT`) |
| `SemanticCriterionSignature` | 6 | — | 8 (`5` / `3`) | `expected_verdict` + prompt-injection `val` case |
| `PolicyCheckRuleSelectionSignature` | 5 | — | 4 (`2` / `2`) | `expected_control_ids` |
| `PolicyCheckParameterExtractionSignature` | 1 | — | 3 (`1` / `2`) | `expected_values` |

## 4. Baseline Evaluation vs. `GEPA` Optimization (`score < 1.0`)

### 4.1 Full 11-Signature Baseline Scorecard (`openai/gpt-6-luna`)

Running `evals.policy.optimize --mode eval` across all 11 curated `val` splits produced the following baseline:

| Signature | `val` Count | Baseline Score | Action Taken |
| --- | --- | --- | --- |
| `PolicyDecompositionSignature` | 2 | `1.0000` | Skipped (`== 1.0`) |
| `PolicyParametersSignature` | 2 | `1.0000` | Skipped (`== 1.0`) |
| `RuleToolSelectionSignature` | 4 | `0.9250` | Compiled (`GEPA --auto light`) |
| `RuleEvidenceBindingsSignature` | 4 | `0.9750` | Compiled (`GEPA --auto light`) |
| `EvidenceDiscoverySignature` | 4 | `1.0000` | Skipped (`== 1.0`) |
| `EvidenceCompletenessSignature` | 4 | `0.9000` | Compiled (`GEPA --auto light`) |
| `RuleSelectionSignature` | 5 | `0.9317` | Compiled (`GEPA --auto light`) |
| `RuleCriterionSignature` | 5 | `1.0000` | Skipped (`== 1.0`) |
| `SemanticCriterionSignature` | 3 | `1.0000` | Skipped (`== 1.0`) |
| `PolicyCheckRuleSelectionSignature` | 2 | `1.0000` | Skipped (`== 1.0`) |
| `PolicyCheckParameterExtractionSignature` | 2 | `1.0000`* | Skipped after `metrics.py` fix |

\* `PolicyCheckParameterExtractionSignature` initially scored `0.0000` because `getattr(pred, "values", None)` in
`evals/policy/metrics.py` collided with `dspy.Prediction.values()` (a built-in method). Reading `pred["values"]` when
present restored its true baseline score of `1.0000`.

### 4.2 `GEPA` Optimization & A/B Comparison (`pocs/policy_demo/compiled/`)

| Signature | Baseline (`val`) | Compiled (`val`) | Key Takeaway |
| --- | --- | --- | --- |
| `RuleToolSelectionSignature` | `0.9250` | `0.9250` | `train` = `1.0`; GEPA skipped reflection (0 train errors). |
| `RuleEvidenceBindingsSignature` | `0.9750` | `0.9750` | `train` = `1.0`; `val[1]` differed on `jira_search`. |
| `EvidenceCompletenessSignature` | `0.9000` | **`1.0000`** | **+0.1000**: `start_at + count >= total` & `limit` rule. |
| `RuleSelectionSignature` | `0.9317` | `0.9333` | Fixed Rule 3 `val[0]` count (`1 -> 2`, PRs `#1` + `#2`). |

### 4.3 What `GEPA` Learned & Live Rule 3 Verification

1. **Prompt evolution highlights**:
   - **`EvidenceCompletenessSignature` (`0.9000 -> 1.0000`)**: `GEPA` evolved explicit instructions to check
     `start_at + count(issues) >= total` for nonnegative totals, and to prefer `arguments.limit` over `data.max_results`
     when `total: -1` (unknown-total sentinel) is returned so truncated small-limit pages cannot slip through.
   - **`RuleSelectionSignature` (Rule 3 `count: 1 -> 2`)**: After adding a `title`-only PR linking case to `train`,
     `GEPA` added explicit guidance: *"When checking whether a PR links to a Jira issue, inspect both its `title` and
     `body`/description. A matching Jira key in either location establishes the link."*
2. **Live Rule 3 verification (`d3f8aad39a1344aaadf7cbafd22acf5a`)**:
   - Running `vatuta policy create` on Rule 3 with `compiled_prompts_dir: "pocs/policy_demo/compiled"` loaded
     `EvidenceCompletenessSignature` (`compiled:cdf3f768bb91`) and `RuleSelectionSignature` (`compiled:c0a69865a3a7`),
     both passing on **attempt 1** (`0` retries).
   - Evaluating the compiled `RuleSelectionSignature` expression against the live GitHub + Jira snapshot selected
     **both** expected subjects: `PR-2` (`fix(PAY-3): retry transient webhook failures`) and `PR-1` (`feat(PAY-2):
     validate idempotency keys on charge requests`).
   - Downstream `RuleCriterionSignature` (`baseline`) hit an `AdapterParseError` on that run, highlighting why
     handling `AdapterParseError` inside stage-local retries is a valuable next hardening step.
