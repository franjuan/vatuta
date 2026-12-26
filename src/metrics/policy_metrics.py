"""Prometheus metrics for policy control evaluation and model usage."""

from prometheus_client import Counter, Histogram

CONTROL_RUNS = Counter("policy_control_runs_total", "Policy control executions.", ["control_id", "status"])
CONTROL_DURATION = Histogram("policy_control_duration_seconds", "Policy control execution duration.", ["control_id"])
CONTROL_ERRORS = Counter("policy_control_errors_total", "Policy control errors.", ["control_id", "code"])
MODEL_TOKENS = Counter("policy_model_tokens_total", "Policy model token usage.", ["model", "kind"])
POLICY_LLM_CALLS = Counter("policy_llm_calls_total", "Policy LLM signature calls.", ["signature", "model", "status"])
POLICY_LLM_DURATION = Histogram(
    "policy_llm_duration_seconds", "Policy LLM signature call duration.", ["signature", "model", "status"]
)
POLICY_LLM_TOKENS = Counter(
    "policy_llm_tokens_total", "Policy LLM token usage by signature.", ["signature", "model", "kind"]
)
POLICY_LLM_VALIDATION_ERRORS = Counter(
    "policy_llm_validation_errors_total", "Policy LLM downstream validation errors.", ["signature", "error_code"]
)
POLICY_CREATION_ATTEMPTS = Histogram(
    "policy_creation_attempts", "Creation attempts per rule.", ["outcome"], buckets=(1, 2, 3, 5)
)


def record_control(control_id: str, status: str, duration: float, errors: list[str]) -> None:
    """Record a control outcome, elapsed seconds, and individual error codes."""
    CONTROL_RUNS.labels(control_id=control_id, status=status).inc()
    CONTROL_DURATION.labels(control_id=control_id).observe(duration)
    for code in errors:
        CONTROL_ERRORS.labels(control_id=control_id, code=code).inc()


def record_model_usage(model: str, usage: dict[str, object]) -> None:
    """Record nonnegative prompt and completion token counts supplied by a provider."""
    for kind in ("prompt_tokens", "completion_tokens"):
        value = usage.get(kind)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            MODEL_TOKENS.labels(model=model, kind=kind).inc(value)


def record_llm_call(signature: str, model: str, duration_seconds: float, status: str, usage: object = None) -> None:
    """Record per-signature LLM call count, duration, and token usage."""
    POLICY_LLM_CALLS.labels(signature=signature, model=model, status=status).inc()
    POLICY_LLM_DURATION.labels(signature=signature, model=model, status=status).observe(max(0.0, duration_seconds))
    if isinstance(usage, dict):
        for kind in ("prompt_tokens", "completion_tokens"):
            value = usage.get(kind)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                POLICY_LLM_TOKENS.labels(signature=signature, model=model, kind=kind).inc(value)


def record_llm_validation_error(signature: str, error_code: str) -> None:
    """Record a downstream validation failure attributed to a DSPy signature call."""
    POLICY_LLM_VALIDATION_ERRORS.labels(signature=signature, error_code=error_code).inc()


def record_creation_attempt(outcome: str, attempts: int) -> None:
    """Record the number of attempts used to construct a rule (`ok` or `error`)."""
    POLICY_CREATION_ATTEMPTS.labels(outcome=outcome).observe(max(1, attempts))
