"""Extract sanitized DSPy evaluation samples from policy invocation traces and snapshots."""

import argparse
import json
from pathlib import Path
from typing import Any

from evals.policy.mine_repairs import mine_repairs_directory
from vatuta.policy.trace import TEXT_REDACTED, redact_secrets

SIGNATURE_INPUTS: dict[str, tuple[str, ...]] = {
    "PolicyDecompositionSignature": ("policy_text", "construction_context"),
    "PolicyParametersSignature": ("policy_text", "construction_context", "tools"),
    "RuleToolSelectionSignature": ("rule", "tools", "feedback"),
    "RuleEvidenceBindingsSignature": (
        "rule",
        "catalog",
        "selected_tools",
        "tool_metadata",
        "construction_context",
        "feedback",
    ),
    "EvidenceDiscoverySignature": ("rule", "available_evidence", "available_parameters", "observations"),
    "EvidenceCompletenessSignature": ("rule", "parameters", "evidence", "observations", "tool_metadata", "feedback"),
    "RuleSelectionSignature": ("rule", "parameters", "evidence", "observations", "tool_metadata", "feedback"),
    "RuleCriterionSignature": ("rule", "parameters", "selection", "selection_tests", "feedback"),
    "SemanticCriterionSignature": ("condition", "subject_ref", "subject"),
    "PolicyCheckRuleSelectionSignature": ("prompt", "observations"),
    "PolicyCheckParameterExtractionSignature": ("prompt", "parameters"),
}


def _has_redacted_text(value: Any) -> bool:
    if isinstance(value, str):
        return TEXT_REDACTED in value
    if isinstance(value, list):
        return any(_has_redacted_text(item) for item in value)
    if isinstance(value, dict):
        return any(_has_redacted_text(item) for item in value.values())
    return False


def _load_snapshots(snapshot_root: Path | None, invocation_id: str) -> dict[str, dict[str, Any]]:
    if snapshot_root is None:
        return {}
    inv_dir = snapshot_root / invocation_id
    if not inv_dir.is_dir():
        return {}
    snapshots: dict[str, dict[str, Any]] = {}
    for file in sorted(inv_dir.glob("*.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        control_id = data.get("control_id")
        if isinstance(control_id, str):
            snapshots[control_id] = data
    return snapshots


def extract_from_trace(trace_path: Path, snapshot_root: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Extract per-signature JSONL records from a single `trace.json` and optional snapshots."""
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    invocation_id = str(trace.get("invocation_id", ""))
    snapshots = _load_snapshots(snapshot_root, invocation_id)
    by_sig: dict[str, list[dict[str, Any]]] = {}

    for stage in trace.get("stages", []):
        stage_input = stage.get("input")
        control_id = stage_input.get("control_id") if isinstance(stage_input, dict) else None
        snapshot = snapshots.get(control_id) if isinstance(control_id, str) else None
        for call in stage.get("llm_calls", []):
            sig = call.get("signature")
            if sig not in SIGNATURE_INPUTS:
                continue
            inputs = call.get("inputs", {})
            response = call.get("response", {})
            if _has_redacted_text(inputs) or _has_redacted_text(response):
                continue
            record = redact_secrets(
                {
                    "invocation_id": invocation_id,
                    "call_id": call.get("call_id"),
                    "signature": sig,
                    "prompt_version": call.get("prompt_version", "baseline"),
                    "inputs": inputs,
                    "response": response,
                    "validation": call.get("validation"),
                    "snapshot": snapshot,
                }
            )
            by_sig.setdefault(sig, []).append(record)
    return by_sig


def extract_directory(trace_root: Path, output_dir: Path, snapshot_root: Path | None = None) -> dict[str, int]:
    """Scan `trace_root` recursively for `trace.json` and write `<Signature>.jsonl` files."""
    counts: dict[str, int] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for trace_file in sorted(trace_root.rglob("trace.json")):
        for sig, rows in extract_from_trace(trace_file, snapshot_root).items():
            buckets.setdefault(sig, []).extend(rows)
    for sig, rows in buckets.items():
        target = output_dir / f"{sig}.jsonl"
        target.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        counts[sig] = len(rows)
    return counts


def main() -> None:
    """CLI entry point for trace-to-JSONL sample extraction."""
    parser = argparse.ArgumentParser(description="Extract DSPy evaluation samples from policy traces.")
    parser.add_argument("--traces", type=Path, required=True, help="Root trace directory (e.g. logs/policy_demo).")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for per-signature JSONL.")
    parser.add_argument("--snapshots", type=Path, default=None, help="Optional capture_eval_dir path.")
    parser.add_argument(
        "--mine-repairs",
        type=Path,
        default=None,
        help="Optional output dir for mined self_repair_verified DSPy datasets.",
    )
    args = parser.parse_args()
    counts = extract_directory(args.traces, args.output, args.snapshots)
    if args.mine_repairs is not None:
        repairs = mine_repairs_directory(args.traces, args.mine_repairs, args.snapshots)
        print(json.dumps({"extracted": counts, "repairs_mined": repairs}, indent=2))
        return
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
