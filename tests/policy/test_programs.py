"""Tests for DSPy program registry, compiled prompt loading, modules, and eval metrics."""

import json
from pathlib import Path
from typing import Any

import dspy
from dspy.utils import DummyLM

from evals.policy.metrics import METRIC_REGISTRY
from vatuta.policy.creation import _capture_snapshot
from vatuta.policy.discovery_module import EvidenceDiscoveryModule
from vatuta.policy.evidence_sample import EvidenceSample
from vatuta.policy.guided_selection_module import GuidedRuleSelectionModule
from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.llm_runner import PROGRAM_REGISTRY, PolicyChatAdapter, run_signature
from vatuta.policy.programs import PolicyProgramRegistry
from vatuta.policy.signatures.policy_decomposition import PolicyDecompositionSignature
from vatuta.policy.signatures.policy_parameters import PolicyParametersSignature
from vatuta.policy.signatures.semantic_criterion import SemanticCriterionSignature


def test_registry_falls_back_to_baseline_and_loads_compiled_artifact(tmp_path: Path) -> None:
    """Registry falls back to baseline when absent and loads saved DSPy JSON when present."""
    registry = PolicyProgramRegistry(default_dir=tmp_path)
    _, version, demos = registry.resolve(PolicyDecompositionSignature)
    assert version == "baseline" and demos == 0

    predictor = dspy.Predict(PolicyDecompositionSignature)
    predictor.signature = predictor.signature.with_instructions("Optimized instructions.")
    predictor.save(str(tmp_path / "PolicyDecompositionSignature.json"))
    registry.clear()

    loaded, version2, demos2 = registry.resolve(PolicyDecompositionSignature)
    assert version2.startswith("compiled:") and demos2 == 0
    assert loaded.signature.instructions == "Optimized instructions."


def test_compiled_program_preserves_system_user_separation_and_trace_metadata(tmp_path: Path) -> None:
    """Compiled instructions and demos never move untrusted user data into the system message."""
    predictor = dspy.Predict(SemanticCriterionSignature)
    predictor.signature = predictor.signature.with_instructions("Compiled semantic instruction.")
    predictor.demos = [
        dspy.Example(
            condition="Has test",
            subject_ref="subject-demo",
            subject={"/body": "Synthetic safe demo"},
            subject_ref_result="subject-demo",
            verdict=True,
        ).with_inputs("condition", "subject_ref", "subject")
    ]
    predictor.save(str(tmp_path / "SemanticCriterionSignature.json"))
    PROGRAM_REGISTRY.clear()

    lm = DummyLM([{"subject_ref_result": "subject-live", "verdict": False}])
    ctx = InvocationContext("compiled-test")
    ctx.compiled_prompts_dir = str(tmp_path)
    with ctx.stage("criterion") as stage:
        run_signature(
            lm,
            SemanticCriterionSignature,
            stage=stage,
            condition="Has rollback",
            subject_ref="subject-live",
            subject={"/body": "untrusted external text"},
        )
        call_id = stage.llm_calls[-1]["call_id"]
    ctx.attach_call_validation(call_id, True)
    PROGRAM_REGISTRY.clear()

    messages = lm.history[-1]["messages"]
    system = " ".join(str(m["content"]) for m in messages if m["role"] == "system")
    assert "Compiled semantic instruction." in system
    assert "untrusted external text" not in system
    assert stage.llm_calls[-1]["prompt_version"].startswith("compiled:")
    assert stage.llm_calls[-1]["demo_count"] == 1
    assert stage.llm_calls[-1]["validation"] == {"passed": True}


def test_composable_loop_modules_execute_with_injectable_executors() -> None:
    """Discovery and guided-selection DSPy modules run bounded loops cleanly."""
    lm_disc = DummyLM([{"done": False, "query": "evidence.items"}, {"done": True, "query": ""}])
    disc = EvidenceDiscoveryModule(query_executor=lambda q: f"ran:{q}", max_queries=3)
    with dspy.context(lm=lm_disc):
        out = disc(rule={"id": "r1"}, available_evidence=[], available_parameters=[])
    assert out.done is True and out.queries == ["evidence.items"]

    pair = {"file": "a.yaml", "id": "a"}
    lm_sel = DummyLM(
        [
            {"done": False, "query": {}, "selected_controls": []},
            {"done": True, "query": {}, "selected_controls": [pair]},
        ]
    )
    sel = GuidedRuleSelectionModule(query_executor=lambda _q: {"controls": [pair], "errors": []}, max_queries=2)
    with dspy.context(lm=lm_sel):
        out_sel = sel(prompt="Check a")
    assert out_sel.done is True and out_sel.selected_controls == [pair]


def test_capture_snapshot_redacts_secrets_and_eval_metrics_score(tmp_path: Path) -> None:
    """Evaluation snapshots redact secrets and offline GEPA metrics return ScoreWithFeedback."""
    ctx = InvocationContext("snap-1")
    ctx.capture_eval_dir = str(tmp_path)
    sample = EvidenceSample(
        data={"items": [{"title": "PR"}], "api_key": "secret-val"},  # pragma: allowlist secret
        arguments={"repo": "acme/app"},
        response={"isError": False},
        tool_metadata={"description": "PRs"},
    )
    _capture_snapshot(ctx, "ctrl-1", {"prs": sample}, {"repo": "acme/app"})
    saved = json.loads((tmp_path / "snap-1" / "ctrl-1.json").read_text(encoding="utf-8"))
    assert saved["evidence"]["prs"]["api_key"] == "[REDACTED]"

    gold: Any = dspy.Example(
        condition="Check", subject_ref="ref-1", subject={"/a": "b"}, expected_verdict=True
    ).with_inputs("condition", "subject_ref", "subject")
    res = METRIC_REGISTRY["SemanticCriterionSignature"](gold, dspy.Prediction(subject_ref_result="wrong", verdict=True))
    assert res.score == 0.0 and "Correlation token mismatch" in res.feedback


def test_policy_chat_adapter_tolerates_marker_spacing() -> None:
    """PolicyChatAdapter normalizes missing whitespace inside ``[[ ## completed ##]]`` markers."""
    raw = (
        "[[ ## parameters ## ]]\n"
        '{"repo": {"description": "Repo", "value_schema": {"type": "string"}}}\n'
        "[[ ## completed ##]]"
    )
    parsed = PolicyChatAdapter().parse(PolicyParametersSignature, raw)
    assert parsed["parameters"]["repo"]["description"] == "Repo"


def test_jsonata_signatures_embed_jsonata_reference() -> None:
    """Discovery, completeness, and selection signatures include the JSONata quick reference."""
    from vatuta.policy.signatures.evidence_completeness import EvidenceCompletenessSignature
    from vatuta.policy.signatures.evidence_discovery import EvidenceDiscoverySignature
    from vatuta.policy.signatures.rule_selection import RuleSelectionSignature

    for sig in (EvidenceDiscoverySignature, EvidenceCompletenessSignature, RuleSelectionSignature):
        prompt = PolicyChatAdapter().format(sig, [], dict.fromkeys(sig.input_fields, ""))[0]["content"]
        assert "JSONata Quick Reference" in prompt and "$append([], expr)" in prompt


def test_score_completeness_penalizes_hardcoded_construction_values() -> None:
    """GEPA completeness metric rejects hardcoded construction_value literals and counterfactual failures."""
    from evals.policy.optimize import load_dataset

    examples = load_dataset(
        Path("pocs/policy_demo/datasets/EvidenceCompletenessSignature.jsonl"),
        "EvidenceCompletenessSignature",
    )
    assert examples
    first = examples[0]
    leaky_pred = dspy.Prediction(
        evidence_checks={
            "find_open_non_draft_pull_requests": {
                "complete_when": 'arguments.owner = "franjuan" and data.incomplete_results = false'
            },
            "find_pay_project_issues": {"complete_when": '$contains(arguments.jql, "project = PAY")'},
        },
        completeness_tests=[
            {
                "description": "ok",
                "evidence": "find_open_non_draft_pull_requests",
                "context": {
                    "data": {"incomplete_results": False},
                    "arguments": {"owner": "franjuan"},
                    "response": {},
                },
                "expected_complete": True,
            },
            {
                "description": "ok2",
                "evidence": "find_pay_project_issues",
                "context": {"data": {}, "arguments": {"jql": "project = PAY"}, "response": {}},
                "expected_complete": True,
            },
        ],
    )
    res = METRIC_REGISTRY["EvidenceCompletenessSignature"](first, leaky_pred)
    assert res.score <= 0.40
    assert "hardcodes construction_value" in res.feedback
    assert "counterfactual cross-parameter" in res.feedback


def test_mine_repairs_from_trace_produces_verified_dataset_and_filters_gold_source(tmp_path: Path) -> None:
    """Self-repaired (failed -> passed) stage calls mine into silver datasets scored by METRIC_REGISTRY."""
    from evals.policy.mine_repairs import mine_repairs_directory
    from evals.policy.optimize import load_dataset
    from vatuta.policy.signatures.rule_criterion import RuleCriterionSignature

    trace_dir = tmp_path / "traces" / "inv-1"
    trace_dir.mkdir(parents=True)
    snap_dir = tmp_path / "snaps" / "inv-1"
    snap_dir.mkdir(parents=True)
    (snap_dir / "ctrl-1.json").write_text(
        json.dumps({"invocation_id": "inv-1", "control_id": "ctrl-1", "evidence": {}, "parameters": {}}),
        encoding="utf-8",
    )
    crit_inputs = {
        "rule": {"id": "ctrl-1", "description": "Check approvals"},
        "parameters": {},
        "selection": "evidence.mrs.items",
        "selection_tests": [],
        "feedback": "",
    }
    good_tests = [
        {
            "description": "ok",
            "subject": {"id": "1", "descriptive_id": "MR 1", "approvals": 1},
            "expected_state": "COMPLIANT",
        },
        {
            "description": "fail",
            "subject": {"id": "2", "descriptive_id": "MR 2", "approvals": 0},
            "expected_state": "NON_COMPLIANT",
        },
    ]
    bad_response: dict[str, Any] = {
        "criterion": {"mode": "deterministic", "expression": "bad("},
        "criterion_tests": [],
    }
    good_response: dict[str, Any] = {
        "criterion": {
            "mode": "deterministic",
            "expression": "subject.approvals >= 1",
            "violation_message": "Need approval",
        },
        "criterion_tests": good_tests,
    }
    trace_payload = {
        "invocation_id": "inv-1",
        "stages": [
            {
                "name": "criterion_authoring",
                "input": {"control_id": "ctrl-1"},
                "llm_calls": [
                    {
                        "call_id": "c1",
                        "signature": "RuleCriterionSignature",
                        "inputs": crit_inputs,
                        "response": bad_response,
                        "validation": {"passed": False, "error_code": "SYNTHETIC_TEST_FAILED", "detail": "CEL error"},
                    },
                    {
                        "call_id": "c2",
                        "signature": "RuleCriterionSignature",
                        "inputs": {**crit_inputs, "feedback": "CEL error"},
                        "response": good_response,
                        "validation": {"passed": True},
                    },
                ],
            },
            {"name": "construction_result", "errors": []},
        ],
    }
    (trace_dir / "trace.json").write_text(json.dumps(trace_payload), encoding="utf-8")

    out_dir = tmp_path / "mined"
    counts = mine_repairs_directory(tmp_path / "traces", out_dir, tmp_path / "snaps")
    assert counts == {"RuleCriterionSignature": 1}

    assert (
        load_dataset(out_dir / "RuleCriterionSignature.jsonl", "RuleCriterionSignature", gold_source="human_curated")
        == []
    )
    examples = load_dataset(
        out_dir / "RuleCriterionSignature.jsonl", "RuleCriterionSignature", gold_source="self_repair_verified"
    )
    assert len(examples) == 1
    assert examples[0].inputs().toDict()["feedback"] == ""
    metric = METRIC_REGISTRY[RuleCriterionSignature.__name__]
    assert metric(examples[0], dspy.Prediction(**bad_response)).score < 1.0
    assert metric(examples[0], dspy.Prediction(**good_response)).score == 1.0
