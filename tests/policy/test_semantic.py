"""Semantic criterion projection and response validation tests."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from dspy import Prediction

from vatuta.policy.models.semantic_criterion import SemanticCriterion
from vatuta.policy.policy_error import PolicyError
from vatuta.policy.semantic import evaluate_semantic


def criterion(paths: list[str]) -> SemanticCriterion:
    """Build a semantic criterion for tests."""
    return SemanticCriterion(
        mode="llm",
        condition="Match {{parameters.policy}}",
        deterministic_insufficiency="Meaning required",
        subject_paths=paths,
        violation_message="Fix {id}",
    )


def test_projects_and_sanitizes_data_without_mutating_subject() -> None:
    """Only requested data reaches the model, with scripts removed and null retained."""
    subject = {
        "id": "1",
        "title": "<p>Safe<script>secret()</script></p>",
        "nested": {"a/b": [None]},
        "unused": "hidden",
    }

    def fake_runner(lm: Any, signature: Any, **kwargs: Any) -> Prediction:
        assert kwargs["subject"] == {"/title": "<p>Safe</p>", "/nested/a~1b/0": None}
        assert kwargs["condition"] == 'Match "policy text"'
        assert "unused" not in str(kwargs["subject"])
        return Prediction(subject_ref_result=kwargs["subject_ref"], verdict=True)

    with patch("vatuta.policy.semantic.run_signature", side_effect=fake_runner) as runner:
        assert evaluate_semantic(criterion(["/title", "/nested/a~1b/0"]), subject, {"policy": "policy text"}, None)
        assert runner.call_count == 1
    assert "<script>" in subject["title"]


def test_missing_subject_path_is_structured_error_without_model_call() -> None:
    """Missing projections fail with subject and pointer details before invoking the model."""
    with patch("vatuta.policy.semantic.run_signature") as runner, pytest.raises(PolicyError) as exc:
        evaluate_semantic(criterion(["/missing"]), {"id": "1"}, {}, None)
    error = exc.value.errors[0]
    assert (error.code, error.stage, error.subject_id) == ("MISSING_SUBJECT_PATH", "criterion", "1")
    assert "/missing" in error.message
    runner.assert_not_called()


@pytest.mark.parametrize("verdict,correlation", [("true", True), (1, True), (True, False), (None, True)])
def test_invalid_model_response_is_rejected(verdict: Any, correlation: bool) -> None:
    """A mismatched token or non-boolean verdict never produces a finding."""

    def fake_runner(lm: Any, signature: Any, **kwargs: Any) -> Prediction:
        return Prediction(subject_ref_result=kwargs["subject_ref"] if correlation else "wrong", verdict=verdict)

    with patch("vatuta.policy.semantic.run_signature", side_effect=fake_runner), pytest.raises(PolicyError):
        evaluate_semantic(criterion(["/title"]), {"id": "1", "title": "ok"}, {"policy": "p"}, None)


def test_provider_request_separates_instructions_and_projected_input() -> None:
    """DSPy sends engine instructions separately from the projected external data."""
    from dspy.utils import DummyLM

    lm = DummyLM([{"subject_ref_result": "subject-token", "verdict": True}])
    with patch("vatuta.policy.semantic.uuid.uuid4", return_value=SimpleNamespace(hex="token")):
        assert evaluate_semantic(
            criterion(["/title"]),
            {"id": "1", "title": "outside data", "private": "not projected"},
            {"policy": "p"},
            lm,
        )
    messages = lm.history[-1]["messages"]
    system = " ".join(str(message["content"]) for message in messages if message["role"] == "system")
    user = " ".join(str(message["content"]) for message in messages if message["role"] == "user")
    assert "outside data" in user
    assert "outside data" not in system
    assert "not projected" not in str(messages)


def test_semantic_trace_masks_projected_external_text() -> None:
    """Provider inputs remain available to the model without exposing projected text in traces."""
    from dspy.utils import DummyLM

    from vatuta.policy.invocation_context import InvocationContext

    lm = DummyLM([{"subject_ref_result": "subject-token", "verdict": True}])
    ctx = InvocationContext("trace-id")
    with (
        ctx.stage("criterion") as stage,
        patch("vatuta.policy.semantic.uuid.uuid4", return_value=SimpleNamespace(hex="token")),
    ):
        assert evaluate_semantic(
            criterion(["/title"]), {"id": "1", "title": "private external text"}, {"policy": "p"}, lm, stage
        )
    assert "private external text" not in str(ctx.stages)
    assert "private external text" in str(lm.history[-1]["messages"])
    sample = ctx.stages[0].llm_calls[0]
    assert sample["subject_id"] == "1" and sample["inputs"]["subject_ref"] == "subject-token"
    assert sample["inputs"]["condition"] == 'Match "p"'


def test_semantic_rejects_ambiguous_correlation_fields() -> None:
    """Two correlation fields are ambiguous even when their values match."""

    def fake_runner(lm: Any, signature: Any, **kwargs: Any) -> Prediction:
        return Prediction(subject_ref=kwargs["subject_ref"], subject_ref_result=kwargs["subject_ref"], verdict=True)

    with patch("vatuta.policy.semantic.run_signature", side_effect=fake_runner), pytest.raises(PolicyError):
        evaluate_semantic(criterion(["/title"]), {"id": "1", "title": "ok"}, {"policy": "p"}, None)


def test_semantic_accepts_contract_correlation_field() -> None:
    """The documented subject_ref response field is accepted with a boolean verdict."""

    def fake_runner(lm: Any, signature: Any, **kwargs: Any) -> Prediction:
        return Prediction(subject_ref=kwargs["subject_ref"], verdict=False)

    with patch("vatuta.policy.semantic.run_signature", side_effect=fake_runner):
        assert not evaluate_semantic(criterion(["/title"]), {"id": "1", "title": "ok"}, {"policy": "p"}, None)
