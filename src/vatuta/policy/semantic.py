"""Singleton semantic policy evaluation with minimal subject projection."""

import json
import re
import uuid
from typing import Any, Optional

from bs4 import BeautifulSoup

from vatuta.metrics.policy_metrics import record_llm_validation_error
from vatuta.policy.llm_runner import run_signature
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.semantic_criterion import SemanticCriterion
from vatuta.policy.models.trace_stage import TraceStage
from vatuta.policy.pointers import resolve_pointer
from vatuta.policy.policy_error import PolicyError
from vatuta.policy.signatures.semantic_criterion import SemanticCriterionSignature

_PARAMETER = re.compile(r"\{\{parameters\.([A-Za-z_][A-Za-z0-9_]*)\}\}")
_HTML = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>")


def _fail(code: str, message: str, subject: dict[str, Any]) -> PolicyError:
    return PolicyError([ErrorDetail(code=code, stage="criterion", message=message, subject_id=subject.get("id"))], 1)


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, str) and _HTML.search(value):
        soup = BeautifulSoup(value, "html.parser")
        for script in soup.find_all("script"):
            script.decompose()
        return str(soup)
    return value


def _projection(criterion: SemanticCriterion, subject: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for path in criterion.subject_paths:
        found, value = resolve_pointer(subject, path)
        if not found:
            raise _fail("MISSING_SUBJECT_PATH", f"Required subject path '{path}' is missing.", subject)
        result[path] = _sanitize(value)
    return result


def validate_semantic_projection(criterion: SemanticCriterion, subject: dict[str, Any]) -> None:
    """Reject missing subject paths before initializing the language model."""
    _projection(criterion, subject)


def _condition(template: str, parameters: dict[str, Any], subject: dict[str, Any]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in parameters:
            raise _fail("MISSING_PARAMETER", f"Required parameter '{name}' is missing.", subject)
        return json.dumps(parameters[name], ensure_ascii=False, allow_nan=False)

    return _PARAMETER.sub(replace, template)


def evaluate_semantic(
    criterion: SemanticCriterion,
    subject: dict[str, Any],
    parameters: dict[str, Any],
    lm: Any,
    stage: Optional[TraceStage] = None,
) -> bool:
    """Evaluate one projected subject and require an exactly correlated boolean verdict."""
    projection = _projection(criterion, subject)
    condition = _condition(criterion.condition, parameters, subject)
    token = f"subject-{uuid.uuid4().hex}"
    sample_count = len(stage.llm_calls) if stage is not None else 0
    try:
        result = run_signature(
            lm, SemanticCriterionSignature, stage=stage, condition=condition, subject_ref=token, subject=projection
        )
        if stage is not None and len(stage.llm_calls) > sample_count:
            stage.llm_calls[-1]["subject_id"] = subject.get("id")
        correlation = [result.get(key) for key in ("subject_ref", "subject_ref_result") if key in result]
        if len(correlation) != 1 or correlation[0] != token or type(result.get("verdict")) is not bool:
            raise ValueError("Invalid semantic response")
        if stage is not None and len(stage.llm_calls) > sample_count:
            stage.llm_calls[-1]["validation"] = {"passed": True}
        return bool(result.verdict)
    except Exception as exc:
        if stage is not None and len(stage.llm_calls) > sample_count:
            stage.llm_calls[-1]["validation"] = {"passed": False, "error_code": "SEMANTIC_EVALUATION_ERROR"}
        record_llm_validation_error("SemanticCriterionSignature", "SEMANTIC_EVALUATION_ERROR")
        raise _fail("SEMANTIC_EVALUATION_ERROR", "Semantic evaluation returned an invalid response.", subject) from exc
