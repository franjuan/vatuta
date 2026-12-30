"""Mine verified self-repair trajectories from policy traces into DSPy evaluation datasets."""

import json
from pathlib import Path
from typing import Any

from vatuta.policy.expressions import run_selection
from vatuta.policy.trace import TEXT_REDACTED, redact_secrets


def _has_redacted(value: Any) -> bool:
    if isinstance(value, str):
        return TEXT_REDACTED in value
    if isinstance(value, list):
        return any(_has_redacted(item) for item in value)
    if isinstance(value, dict):
        return any(_has_redacted(item) for item in value.values())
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


def _trace_succeeded(trace: dict[str, Any]) -> bool:
    if trace.get("errors"):
        return False
    for stage in trace.get("stages", []):
        if stage.get("name") == "construction_result" and stage.get("errors"):
            return False
    return bool(trace.get("stages"))


def _schemas_from_metadata(tool_metadata: dict[str, Any]) -> dict[str, Any]:
    schemas: dict[str, Any] = {}
    for server, tools in tool_metadata.items():
        if not isinstance(tools, dict):
            continue
        for tool_name, meta in tools.items():
            if isinstance(meta, dict) and isinstance(meta.get("inputSchema"), dict):
                schemas[f"{server}.{tool_name}"] = meta["inputSchema"]
    return schemas


def _completeness_gold(response: dict[str, Any], snapshot: dict[str, Any] | None) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for raw in response.get("completeness_tests", []):
        if not isinstance(raw, dict):
            continue
        ctx = raw.get("context", {})
        cases.append(
            {
                "description": raw.get("description", "verified synthetic case"),
                "evidence": raw.get("evidence"),
                "data": ctx.get("data", {}),
                "arguments": ctx.get("arguments", {}),
                "response": ctx.get("response", {}),
                "expected_complete": bool(raw.get("expected_complete")),
            }
        )
    if snapshot and isinstance(snapshot.get("evidence"), dict):
        args_map = snapshot.get("arguments", {})
        resp_map = snapshot.get("responses", {})
        for ev_name, data in snapshot["evidence"].items():
            cases.append(
                {
                    "description": f"live snapshot '{ev_name}'",
                    "evidence": ev_name,
                    "data": data,
                    "arguments": args_map.get(ev_name, {}),
                    "response": resp_map.get(ev_name, {}),
                    "expected_complete": True,
                }
            )
    return cases


def _selection_gold(response: dict[str, Any], snapshot: dict[str, Any] | None) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for raw in response.get("selection_tests", []):
        if not isinstance(raw, dict):
            continue
        expected = raw.get("expected_subjects")
        count = 0 if raw.get("expected_outcome") == "NOT_APPLICABLE" else len(expected or [])
        fields = (
            sorted(expected[0]) if isinstance(expected, list) and expected and isinstance(expected[0], dict) else []
        )
        cases.append(
            {
                "description": raw.get("description", "verified selection case"),
                "mock_evidence": raw.get("mock_evidence", {}),
                "parameters": raw.get("parameters", {}),
                "expected_count": count,
                "required_fields": fields,
            }
        )
    expr = response.get("selection")
    if snapshot and isinstance(expr, str) and isinstance(snapshot.get("evidence"), dict):
        try:
            selected = run_selection(expr, snapshot["evidence"], snapshot.get("parameters", {}))
            fields = sorted(selected[0]) if selected and isinstance(selected[0], dict) else []
            cases.append(
                {
                    "description": "live snapshot selection",
                    "mock_evidence": snapshot["evidence"],
                    "parameters": snapshot.get("parameters", {}),
                    "expected_count": len(selected),
                    "required_fields": fields,
                }
            )
        except Exception:
            pass
    return cases


def _criterion_gold(response: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "description": raw.get("description", "verified criterion case"),
            "subject": raw.get("subject", {}),
            "parameters": raw.get("parameters", {}),
            "expected_state": raw.get("expected_state", "COMPLIANT"),
        }
        for raw in response.get("criterion_tests", [])
        if isinstance(raw, dict)
    ]


def _build_gold(
    signature: str,
    first_inputs: dict[str, Any],
    verified_response: dict[str, Any],
    snapshot: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if signature == "RuleToolSelectionSignature":
        pairs = [
            f"{item['server']}.{item['tool']}"
            for item in verified_response.get("selected_tools", [])
            if isinstance(item, dict) and "server" in item and "tool" in item
        ]
        return {"tools": first_inputs.get("tools", {}), "expected_tools": pairs}
    if signature == "RuleEvidenceBindingsSignature":
        pairs = [
            f"{item['server']}.{item['tool']}"
            for item in verified_response.get("evidence", [])
            if isinstance(item, dict) and "server" in item and "tool" in item
        ]
        return {
            "tools": first_inputs.get("tools", {}),
            "live_schemas": _schemas_from_metadata(first_inputs.get("tool_metadata", {})),
            "expected_tools": pairs,
        }
    if signature == "EvidenceCompletenessSignature":
        return {
            "evidence": first_inputs.get("evidence", []),
            "gold_completeness_cases": _completeness_gold(verified_response, snapshot),
        }
    if signature == "RuleSelectionSignature":
        return {"gold_selection_cases": _selection_gold(verified_response, snapshot)}
    if signature == "RuleCriterionSignature":
        return {"gold_subjects": _criterion_gold(verified_response)}
    return None


def _group_calls(trace: dict[str, Any]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for stage in trace.get("stages", []):
        stage_in = stage.get("input")
        control_id = stage_in.get("control_id") if isinstance(stage_in, dict) else None
        if not isinstance(control_id, str):
            continue
        for call in stage.get("llm_calls", []):
            sig = call.get("signature")
            if isinstance(sig, str):
                grouped.setdefault((control_id, sig), []).append(call)
    return grouped


def mine_repairs_from_trace(trace_path: Path, snapshot_root: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Extract `(failed attempt 1 -> verified attempt k)` pairs as `self_repair_verified` records."""
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    if not _trace_succeeded(trace):
        return {}
    invocation_id = str(trace.get("invocation_id", ""))
    snapshots = _load_snapshots(snapshot_root, invocation_id)
    by_sig: dict[str, list[dict[str, Any]]] = {}

    for (control_id, sig), calls in _group_calls(trace).items():
        if len(calls) < 2:
            continue
        first, last = calls[0], calls[-1]
        first_val = first.get("validation") or {}
        last_val = last.get("validation") or {}
        if first_val.get("passed") is not False or last_val.get("passed") is not True:
            continue
        inputs = first.get("inputs", {})
        resp = last.get("response", {})
        if _has_redacted(inputs) or _has_redacted(resp):
            continue
        gold = _build_gold(sig, inputs, resp, snapshots.get(control_id))
        if gold is None:
            continue
        record = redact_secrets(
            {
                "split": "train",
                "gold_source": "self_repair_verified",
                "inputs": inputs,
                "gold": gold,
                "repair_metadata": {
                    "invocation_id": invocation_id,
                    "control_id": control_id,
                    "failed_call_id": first.get("call_id"),
                    "verified_call_id": last.get("call_id"),
                    "attempts": len(calls),
                    "initial_error": first_val,
                },
            }
        )
        by_sig.setdefault(sig, []).append(record)
    return by_sig


def mine_repairs_directory(trace_root: Path, output_dir: Path, snapshot_root: Path | None = None) -> dict[str, int]:
    """Scan `trace_root` for `trace.json` and write mined `self_repair_verified` JSONL files."""
    counts: dict[str, int] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for trace_file in sorted(trace_root.rglob("trace.json")):
        for sig, rows in mine_repairs_from_trace(trace_file, snapshot_root).items():
            buckets.setdefault(sig, []).extend(rows)
    for sig, rows in buckets.items():
        target = output_dir / f"{sig}.jsonl"
        target.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        counts[sig] = len(rows)
    return counts
