"""Policy metric recording tests."""

from unittest.mock import patch

from dspy.utils import DummyLM

from vatuta.metrics.policy_metrics import (
    CONTROL_DURATION,
    CONTROL_ERRORS,
    CONTROL_RUNS,
    MODEL_TOKENS,
    POLICY_CREATION_ATTEMPTS,
    POLICY_LLM_CALLS,
    POLICY_LLM_TOKENS,
    POLICY_LLM_VALIDATION_ERRORS,
    record_control,
    record_creation_attempt,
    record_llm_call,
    record_llm_validation_error,
    record_model_usage,
)
from vatuta.policy.llm_runner import run_signature
from vatuta.policy.signatures.policy_check_parameter_extraction import PolicyCheckParameterExtractionSignature


def test_provider_usage_is_forwarded_to_metrics() -> None:
    """Model token counts from a provider sample reach the metrics recorder."""
    model = DummyLM([{"values": {}}])
    sample = {"model": "test-model", "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
    with (
        patch("vatuta.policy.llm_runner._sample", return_value=sample),
        patch("vatuta.policy.llm_runner.record_model_usage") as record,
    ):
        run_signature(model, PolicyCheckParameterExtractionSignature, prompt="check", parameters=[])
    record.assert_called_once_with("test-model", sample["usage"])


def test_control_metrics_record_status_and_errors() -> None:
    """Control outcome and errors increment their respective samples."""
    runs = CONTROL_RUNS.labels(control_id="metric-test", status="ERROR")
    errors = CONTROL_ERRORS.labels(control_id="metric-test", code="TEST_ERROR")
    duration = CONTROL_DURATION.labels(control_id="metric-test")
    previous_runs, previous_errors = runs._value.get(), errors._value.get()
    previous_duration = duration._sum.get()
    record_control("metric-test", "ERROR", 0.25, ["TEST_ERROR"])
    assert runs._value.get() == previous_runs + 1
    assert errors._value.get() == previous_errors + 1
    assert duration._sum.get() == previous_duration + 0.25


def test_model_usage_records_only_nonnegative_integer_counts() -> None:
    """Malformed or negative usage counts are ignored."""
    prompt = MODEL_TOKENS.labels(model="metric-test", kind="prompt_tokens")
    completion = MODEL_TOKENS.labels(model="metric-test", kind="completion_tokens")
    previous_prompt, previous_completion = prompt._value.get(), completion._value.get()
    record_model_usage("metric-test", {"prompt_tokens": 10, "completion_tokens": -1})
    assert prompt._value.get() == previous_prompt + 10
    assert completion._value.get() == previous_completion


def test_per_signature_llm_and_validation_metrics() -> None:
    """Per-signature LLM calls, token usage, validation errors, and creation attempts are recorded."""
    calls = POLICY_LLM_CALLS.labels(signature="RuleSelectionSignature", model="m1", status="ok")
    tokens = POLICY_LLM_TOKENS.labels(signature="RuleSelectionSignature", model="m1", kind="prompt_tokens")
    verrs = POLICY_LLM_VALIDATION_ERRORS.labels(signature="RuleSelectionSignature", error_code="SYNTHETIC_TEST_FAILED")
    attempts = POLICY_CREATION_ATTEMPTS.labels(outcome="ok")

    prev_c, prev_t, prev_v, prev_a = calls._value.get(), tokens._value.get(), verrs._value.get(), attempts._sum.get()
    record_llm_call("RuleSelectionSignature", "m1", 0.5, "ok", {"prompt_tokens": 12, "completion_tokens": 4})
    record_llm_validation_error("RuleSelectionSignature", "SYNTHETIC_TEST_FAILED")
    record_creation_attempt("ok", 2)

    assert calls._value.get() == prev_c + 1
    assert tokens._value.get() == prev_t + 12
    assert verrs._value.get() == prev_v + 1
    assert attempts._sum.get() == prev_a + 2
