"""Single boundary for DSPy calls: compiled programs, per-call context, and trace samples."""

import logging
import re
import time
import uuid
from typing import Any, Optional, cast

import dspy
from dspy.adapters.chat_adapter import ChatAdapter

from vatuta.metrics.policy_metrics import record_llm_call, record_model_usage
from vatuta.policy.invocation_context import COMPILED_PROMPTS_DIR, PROMPT_REDACTION
from vatuta.policy.models.trace_stage import TraceStage
from vatuta.policy.programs import PolicyProgramRegistry
from vatuta.policy.trace import redact_secrets, sanitize_prompt_sample

logger = logging.getLogger(__name__)

PROGRAM_REGISTRY = PolicyProgramRegistry()
_MARKER_RE = re.compile(r"^\s*\[\[\s*##\s*(\w+)\s*##\s*\]\]")


class PolicyChatAdapter(ChatAdapter):
    """ChatAdapter that tolerates missing whitespace inside ``[[ ## <field> ## ]]`` markers."""

    def __init__(self) -> None:
        """Initialize the adapter with JSON fallback disabled to preserve ChatAdapter semantics."""
        super().__init__(use_json_adapter_fallback=False)

    def parse(self, signature: type[dspy.Signature], completion: str) -> dict[str, Any]:
        """Normalize marker spacing per line before delegating to ``ChatAdapter.parse``."""
        normalized = "\n".join(
            _MARKER_RE.sub(lambda m: f"[[ ## {m.group(1)} ## ]]", line) for line in completion.splitlines()
        )
        return cast(dict[str, Any], super().parse(signature, normalized))


_SENSITIVE_SIGNATURES = {
    "SemanticCriterionSignature",
    "EvidenceDiscoverySignature",
    "EvidenceCompletenessSignature",
    "RuleSelectionSignature",
    "RuleCriterionSignature",
}
_REDACTED_INPUT_KEYS = {"subject", "observations", "selection_tests", "tool_metadata"}
_TEST_REDACTED_SIGNATURES = {"RuleSelectionSignature", "EvidenceCompletenessSignature"}


def _redact_messages(messages: Any) -> Any:
    if not isinstance(messages, list):
        return messages
    return [{**msg, "content": "[TEXT_REDACTED]"} if msg.get("role") != "system" else msg for msg in messages]


def _redact_sensitive_payload(
    sig_name: str, inputs: dict[str, Any], messages: Any, outputs: Any
) -> tuple[dict[str, Any], Any, Any]:
    safe_inputs = {key: ("[TEXT_REDACTED]" if key in _REDACTED_INPUT_KEYS else val) for key, val in inputs.items()}
    safe_messages = _redact_messages(messages)
    if sig_name == "SemanticCriterionSignature":
        return safe_inputs, safe_messages, outputs
    safe_outputs = sanitize_prompt_sample(outputs)
    if sig_name in _TEST_REDACTED_SIGNATURES:
        for key in ("selection_tests", "completeness_tests"):
            if key in safe_outputs:
                safe_outputs[key] = "[REDACTED]"
    return safe_inputs, safe_messages, safe_outputs


def _sample(
    lm: Any,
    signature: type[dspy.Signature],
    inputs: dict[str, Any],
    outputs: Any,
    elapsed: float,
    redact_samples: Optional[bool] = None,
    call_id: Optional[str] = None,
    prompt_version: str = "baseline",
    demo_count: int = 0,
) -> dict[str, Any]:
    history = getattr(lm, "history", None) or []
    last = history[-1] if history else {}
    should_redact = PROMPT_REDACTION.get() if redact_samples is None else redact_samples
    sig_name = signature.__name__
    sensitive = should_redact and (bool(inputs.get("tool_metadata")) or sig_name in _SENSITIVE_SIGNATURES)
    raw_messages = last.get("messages")
    if sensitive:
        safe_inputs, messages, safe_outputs = _redact_sensitive_payload(sig_name, inputs, raw_messages, outputs)
    else:
        safe_inputs, messages, safe_outputs = dict(inputs), raw_messages, outputs
    return cast(
        dict[str, Any],
        redact_secrets(
            {
                "call_id": call_id or uuid.uuid4().hex[:12],
                "signature": sig_name,
                "prompt_version": prompt_version,
                "demo_count": demo_count,
                "model": getattr(lm, "model", "unknown"),
                "duration_ms": round(elapsed * 1000, 3),
                "inputs": safe_inputs,
                "messages": messages,
                "response": safe_outputs,
                "usage": last.get("usage"),
            }
        ),
    )


def run_signature(
    lm: Any, signature: type[dspy.Signature], stage: Optional[TraceStage] = None, **inputs: Any
) -> dspy.Prediction:
    """Run one atomic DSPy signature with a per-call adapter context.

    Engine instructions stay in the signature (system message); runtime values go only through input fields.

    Args:
        lm (Any): A `dspy.LM` (or a compatible test double such as `DummyLM`).
        signature (type[dspy.Signature]): Atomic signature class.
        stage (Optional[TraceStage]): Stage that receives a sanitized prompt/response sample.
        **inputs (Any): Values for the signature input fields.

    Returns:
        dspy.Prediction: The structured prediction.
    """
    model_name = getattr(lm, "model", "unknown")
    predictor, prompt_version, demo_count = PROGRAM_REGISTRY.resolve(signature, COMPILED_PROMPTS_DIR.get())
    call_id = uuid.uuid4().hex[:12]
    logger.info("LLM call %s started (model=%s, prompt=%s)", signature.__name__, model_name, prompt_version)
    started = time.perf_counter()
    try:
        with dspy.context(lm=lm, adapter=PolicyChatAdapter()):
            prediction = predictor(**inputs)
    except Exception:
        elapsed = time.perf_counter() - started
        record_llm_call(signature.__name__, model_name, elapsed, "error")
        raise
    elapsed = time.perf_counter() - started
    logger.info("LLM call %s finished in %.1fms (model=%s)", signature.__name__, elapsed * 1000, model_name)
    sample = _sample(
        lm,
        signature,
        inputs,
        prediction.toDict(),
        elapsed,
        call_id=call_id,
        prompt_version=prompt_version,
        demo_count=demo_count,
    )
    if isinstance(sample.get("usage"), dict):
        record_model_usage(str(sample.get("model", "unknown")), sample["usage"])
    record_llm_call(signature.__name__, str(sample.get("model", model_name)), elapsed, "ok", sample.get("usage"))
    if stage is not None:
        stage.llm_calls.append(sample)
    return prediction
