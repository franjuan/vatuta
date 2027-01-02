"""Offline baseline evaluation, GEPA optimization, and A/B comparison for Policy Checker."""

import argparse
import json
from pathlib import Path
from typing import Any

import dspy
from dspy.teleprompt import GEPA

from evals.policy.extract_samples import SIGNATURE_INPUTS
from evals.policy.metrics import METRIC_REGISTRY
from vatuta.llm.provider import LLMProviderManager
from vatuta.models.config import ConfigLoader
from vatuta.policy.llm_runner import PolicyChatAdapter
from vatuta.policy.programs import DEFAULT_COMPILED_DIR
from vatuta.policy.signatures.evidence_completeness import EvidenceCompletenessSignature
from vatuta.policy.signatures.evidence_discovery import EvidenceDiscoverySignature
from vatuta.policy.signatures.policy_check_parameter_extraction import PolicyCheckParameterExtractionSignature
from vatuta.policy.signatures.policy_check_rule_selection import PolicyCheckRuleSelectionSignature
from vatuta.policy.signatures.policy_decomposition import PolicyDecompositionSignature
from vatuta.policy.signatures.policy_parameters import PolicyParametersSignature
from vatuta.policy.signatures.rule_criterion import RuleCriterionSignature
from vatuta.policy.signatures.rule_evidence_bindings import RuleEvidenceBindingsSignature
from vatuta.policy.signatures.rule_selection import RuleSelectionSignature
from vatuta.policy.signatures.rule_tool_selection import RuleToolSelectionSignature
from vatuta.policy.signatures.semantic_criterion import SemanticCriterionSignature

SIGNATURES: dict[str, type[dspy.Signature]] = {
    "PolicyDecompositionSignature": PolicyDecompositionSignature,
    "PolicyParametersSignature": PolicyParametersSignature,
    "RuleToolSelectionSignature": RuleToolSelectionSignature,
    "RuleEvidenceBindingsSignature": RuleEvidenceBindingsSignature,
    "EvidenceDiscoverySignature": EvidenceDiscoverySignature,
    "EvidenceCompletenessSignature": EvidenceCompletenessSignature,
    "RuleSelectionSignature": RuleSelectionSignature,
    "RuleCriterionSignature": RuleCriterionSignature,
    "SemanticCriterionSignature": SemanticCriterionSignature,
    "PolicyCheckRuleSelectionSignature": PolicyCheckRuleSelectionSignature,
    "PolicyCheckParameterExtractionSignature": PolicyCheckParameterExtractionSignature,
}


def load_dataset(
    path: Path, signature_name: str, split: str | None = None, gold_source: str | None = None
) -> list[dspy.Example]:
    """Load `dspy.Example` records from a JSONL file, optionally filtered by `split` and `gold_source`."""
    input_keys = SIGNATURE_INPUTS[signature_name]
    examples: list[dspy.Example] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if split is not None and row.get("split", "train") != split:
            continue
        if gold_source not in (None, "all") and row.get("gold_source", "human_curated") != gold_source:
            continue
        fields = {**row.get("inputs", {}), **row.get("gold", {})}
        examples.append(dspy.Example(**fields).with_inputs(*input_keys))
    return examples


def _extract_score(item: Any) -> float:
    raw = item[2] if isinstance(item, tuple) and len(item) >= 3 else item
    return float(raw.score) if hasattr(raw, "score") else float(raw)


def evaluate_program(
    program: dspy.Module,
    dataset: list[dspy.Example],
    metric: Any,
    lm: dspy.LM,
    num_threads: int = 2,
) -> dict[str, Any]:
    """Evaluate a DSPy program on `dataset` and return aggregate score + per-case feedback."""
    with dspy.context(lm=lm, adapter=PolicyChatAdapter()):
        evaluator = dspy.Evaluate(devset=dataset, metric=metric, num_threads=num_threads, display_progress=False)
        result = evaluator(program)
    scores = [_extract_score(item) for item in getattr(result, "results", [])]
    avg = sum(scores) / len(scores) if scores else 0.0
    return {"score": round(avg, 4), "count": len(dataset)}


def compile_with_gepa(
    signature_name: str,
    trainset: list[dspy.Example],
    valset: list[dspy.Example],
    task_lm: dspy.LM,
    reflection_lm: dspy.LM,
    output_dir: Path,
    auto: str = "light",
    num_threads: int = 2,
) -> Path:
    """Optimize `signature_name` instructions using GEPA and save `<Signature>.json`."""
    sig = SIGNATURES[signature_name]
    metric = METRIC_REGISTRY[signature_name]
    student = dspy.Predict(sig)
    optimizer = GEPA(
        metric=metric,
        auto=auto,
        reflection_lm=reflection_lm,
        num_threads=num_threads,
        add_format_failure_as_feedback=True,
    )
    with dspy.context(lm=task_lm, adapter=PolicyChatAdapter()):
        compiled = optimizer.compile(student, trainset=trainset, valset=valset or trainset)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{signature_name}.json"
    compiled.save(str(target))
    return target


def main() -> None:
    """CLI entry point for offline evaluation, GEPA compilation, and A/B comparison."""
    parser = argparse.ArgumentParser(description="Evaluate and optimize Policy Checker DSPy signatures with GEPA.")
    parser.add_argument("--config", type=Path, required=True, help="Vatuta YAML config with LLM backends.")
    parser.add_argument("--signature", choices=sorted(SIGNATURES), required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="Path to <Signature>.jsonl dataset.")
    parser.add_argument("--mode", choices=("eval", "compile", "compare"), default="eval")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_COMPILED_DIR)
    parser.add_argument("--auto", choices=("light", "medium", "heavy"), default="light")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--gold-source",
        choices=("all", "human_curated", "self_repair_verified"),
        default="all",
        help="Filter dataset rows by gold_source provenance.",
    )
    args = parser.parse_args()

    cfg = ConfigLoader.load(str(args.config))
    if not cfg.llm_backends:
        raise ValueError("Configuration must define an `llm_backends:` section for DSPy optimization.")
    manager = LLMProviderManager(cfg.llm_backends)
    backend = cfg.resolve_policy_backend("creation")
    if backend is None:
        raise ValueError("Set `policy.creation_backend` when multiple `llm_backends` are configured.")
    task_lm = manager.get_dspy_lm(backend, role="eval")
    reflection_lm = manager.get_dspy_lm(backend, role="reflection")

    sig = SIGNATURES[args.signature]
    metric = METRIC_REGISTRY[args.signature]
    trainset = load_dataset(args.dataset, args.signature, split="train", gold_source=args.gold_source)
    valset = load_dataset(args.dataset, args.signature, split="val", gold_source=args.gold_source) or trainset

    if args.mode == "eval":
        report = evaluate_program(dspy.Predict(sig), valset, metric, task_lm, args.threads)
        print(json.dumps({"signature": args.signature, "baseline": report}, indent=2))
        return

    if args.mode == "compile":
        artifact = compile_with_gepa(
            args.signature, trainset, valset, task_lm, reflection_lm, args.output_dir, args.auto, args.threads
        )
        print(json.dumps({"signature": args.signature, "artifact": str(artifact)}, indent=2))
        return

    baseline = evaluate_program(dspy.Predict(sig), valset, metric, task_lm, args.threads)
    artifact = args.output_dir / f"{args.signature}.json"
    compiled_prog = dspy.Predict(sig)
    compiled_prog.load(str(artifact))
    compiled_report = evaluate_program(compiled_prog, valset, metric, task_lm, args.threads)
    print(json.dumps({"signature": args.signature, "baseline": baseline, "compiled": compiled_report}, indent=2))


if __name__ == "__main__":
    main()
