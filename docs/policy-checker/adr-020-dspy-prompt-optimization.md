# ADR-020: Offline DSPy Prompt Optimization and Compiled Artifact Registry

**Date**: 2026-12-23
**Status**: Accepted
**Feature**: [Policy Validation Engine specification](../../specs/002-policy-checker/spec.md)

## Context

The Policy Checker uses atomic `dspy.Signature` definitions in `src/policy/signatures/` invoked through
`run_signature()` in `src/policy/llm_runner.py`. Previously, `run_signature()` instantiated an ephemeral
`dspy.Predict(signature)` on every call, making it impossible to evaluate, optimize, or version prompts. In addition,
`RuleSelectionSignature` coupled four complex outputs (`selection`, `selection_tests`, `evidence_checks`,
`completeness_tests`) in one call, increasing output truncation and latency.

## Decision

1. **Offline Optimization Only (GEPA)**:
   - Optimize prompts strictly offline using `GEPA` (`ScoreWithFeedback`) over curated multi-domain datasets and
     evaluation snapshots (`evals/policy/`). Never mutate prompts or self-repair instructions at runtime.
   - Preserve [ADR-011](adr-011-authoring-execution-separation.md),
     [ADR-018](adr-018-semantic-criterion-exception.md), and [ADR-019](adr-019-file-based-policy-operations.md).
2. **Compiled Artifact Registry (`src/policy/programs.py`)**:
   - Load compiled JSON artifacts deterministically via `PolicyProgramRegistry`, defaulting to `src/policy/compiled/`
     and overridable via `policy.compiled_prompts_dir`. Fall back to `dspy.Predict(signature)` (`"baseline"`) when an
     artifact is absent.
   - Record `call_id`, `prompt_version` (`"baseline"` or `"compiled:<sha256>"`), `demo_count`, and downstream
     `validation` outcomes in `trace.json` `llm_calls`.
3. **Split Completeness from Subject Selection**:
   - Split `RuleSelectionSignature` into `EvidenceCompletenessSignature` (`evidence_checks`, `completeness_tests`) and
     `RuleSelectionSignature` (`selection`, `selection_tests`) to reduce response size and isolate metrics.
4. **Prompt Injection Boundary for `demos`**:
   - Prefer instruction-only GEPA optimization (`0` demos). Any few-shot `demos` stored in compiled artifacts MUST
     come exclusively from curated synthetic examples, never raw repository, ticket, or `tool_metadata` text.
   - Maintain `system` (instructions) vs. `user` (untrusted inputs) separation verified by unit tests.
5. **Per-Signature Telemetry & Evaluation Snapshots**:
   - Track per-signature Prometheus metrics in `src/metrics/policy_metrics.py` and allow opt-in evaluation snapshots
     via `policy.capture_eval_dir` (disabled by default; credentials redacted via `redact_secrets()`).

## Consequences

- Positive: Prompts can be measured with `dspy.Evaluate`, improved with `GEPA`, and A/B tested before promotion.
- Positive: Production traces attribute failures to exact `call_id` and `prompt_version` values.
- Tradeoff: `creation.py` issues one extra authoring call (`completeness_authoring`) per rule with smaller payloads.
