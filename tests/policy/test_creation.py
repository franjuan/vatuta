"""Tests for policy authoring signatures and construction stages."""

from typing import Any
from unittest.mock import patch

import dspy
import pytest
from dspy import Prediction

from src.policy.config import PolicyConfig
from src.policy.creation import (
    _discover,
    collect_declarations,
    create_controls,
    decompose_policy,
    validate_synthetic_tests,
)
from src.policy.invocation_context import InvocationContext
from src.policy.models.control_definition import ControlDefinition
from src.policy.models.policy_create_request import PolicyCreateRequest
from src.policy.policy_error import PolicyError
from src.policy.signatures.evidence_completeness import EvidenceCompletenessSignature
from src.policy.signatures.evidence_discovery import EvidenceDiscoverySignature
from src.policy.signatures.policy_decomposition import PolicyDecompositionSignature
from src.policy.signatures.rule_criterion import RuleCriterionSignature
from src.policy.signatures.rule_evidence_and_parameters import RuleEvidenceAndParametersSignature
from src.policy.signatures.rule_selection import RuleSelectionSignature
from tests.policy.fake_mcp_server import FakeMCPServer, completeness_prediction, draft_evidence, selection_prediction


def test_discovery_limits_queries_and_bounds_observations(policy_config: PolicyConfig) -> None:
    """Discovery truncates evidence observations and stops at its configured query budget."""
    policy_config.discovery_max_queries = 2
    policy_config.discovery_max_output_bytes = 32
    rule = {"id": "r", "description": "rule", "tags": [], "source": {}, "evidence": []}
    response = Prediction(done=False, query="evidence.payload")
    with patch("src.policy.creation.run_signature", return_value=response) as model:
        observations = _discover(rule, {"payload": "x" * 200}, {}, InvocationContext(), policy_config, None)
    assert model.call_count == 2
    assert len(observations) == 2
    assert all(len(item["result"].encode("utf-8")) <= 32 for item in observations)
    assert all("[TRUNCATED]" in item["result"] for item in observations)


def test_discovery_stops_when_model_confirms(policy_config: PolicyConfig) -> None:
    """Discovery does not perform further model queries after confirmation."""
    rule = {"id": "r", "description": "rule", "tags": [], "source": {}, "evidence": []}
    responses = [Prediction(done=False, query="evidence.missing"), Prediction(done=True)]
    with patch("src.policy.creation.run_signature", side_effect=responses) as model:
        observations = _discover(rule, {}, {}, InvocationContext(), policy_config, None)
    assert model.call_count == 2
    assert len(observations) == 1


def test_discovery_sanitizes_external_html_before_model_observation(policy_config: PolicyConfig) -> None:
    """Projected evidence sent back to the model excludes executable script content."""
    rule = {"id": "r", "description": "rule", "tags": [], "source": {}, "evidence": []}
    responses = [Prediction(done=False, query="evidence.payload"), Prediction(done=True)]
    with patch("src.policy.creation.run_signature", side_effect=responses) as model:
        _discover(
            rule, {"payload": "<p>Safe<script>secret()</script></p>"}, {}, InvocationContext(), policy_config, None
        )
    observations = model.call_args_list[-1].kwargs["observations"]
    assert "Safe" in str(observations) and "secret()" not in str(observations)


def test_criterion_authoring_prefers_deterministic_evaluation() -> None:
    """The authoring instruction explicitly prefers CEL and requires semantic justification."""
    instructions = RuleCriterionSignature.instructions.lower()
    assert "prefer" in instructions and "deterministic cel" in instructions
    assert "insufficient" in instructions


def test_authoring_signatures_separate_data_and_structured_outputs() -> None:
    """Every stage exposes explicit data inputs and structured model outputs."""
    signatures: list[tuple[type[dspy.Signature], set[str], set[str]]] = [
        (PolicyDecompositionSignature, {"policy_text", "construction_context"}, {"rules"}),
        (
            RuleEvidenceAndParametersSignature,
            {"rule", "catalog", "tools", "tool_metadata", "construction_context", "feedback"},
            {"parameters", "evidence"},
        ),
        (
            EvidenceDiscoverySignature,
            {"rule", "available_evidence", "available_parameters", "observations"},
            {"done", "query"},
        ),
        (
            EvidenceCompletenessSignature,
            {"rule", "parameters", "evidence", "observations", "tool_metadata"},
            {"evidence_checks", "completeness_tests"},
        ),
        (
            RuleSelectionSignature,
            {"rule", "parameters", "evidence", "observations", "tool_metadata"},
            {"selection", "selection_tests"},
        ),
        (
            RuleCriterionSignature,
            {"rule", "parameters", "selection", "selection_tests"},
            {"criterion", "criterion_tests"},
        ),
    ]
    for signature, inputs, outputs in signatures:
        assert set(signature.input_fields) == inputs
        assert set(signature.output_fields) == outputs
        assert signature.instructions


def test_authoring_provider_separates_policy_from_instructions() -> None:
    """Policy text and caller context appear in the data message, not the engine instructions."""
    from dspy.utils import DummyLM

    from src.policy.llm_runner import run_signature

    lm = DummyLM([{"rules": []}])
    run_signature(lm, PolicyDecompositionSignature, policy_text="untrusted policy text", construction_context="context")
    messages = lm.history[-1]["messages"]
    system = " ".join(str(message["content"]) for message in messages if message["role"] == "system")
    user = " ".join(str(message["content"]) for message in messages if message["role"] == "user")
    assert "untrusted policy text" in user and "untrusted policy text" not in system


def test_decomposition_assigns_stable_ids_and_verifies_excerpts() -> None:
    """Rules preserve the policy excerpt and use deduplicated deterministic slugs."""
    request = PolicyCreateRequest(
        policy_text="Tickets need approval. Changes need review.", policy_id="release", tags=["audit"]
    )
    rules: list[dict[str, Any]] = [
        {
            "rule_id": "ticket-approved",
            "description": "Approve tickets",
            "excerpt": "Tickets need approval.",
            "inferred_tags": ["audit", "tickets"],
        },
        {
            "rule_id": "release-review",
            "description": "Review changes",
            "excerpt": "Changes need review.",
            "inferred_tags": [],
        },
    ]
    with patch("src.policy.creation.run_signature", return_value=Prediction(rules=rules)):
        result = decompose_policy(request, InvocationContext("123"), None)
    assert [rule["id"] for rule in result] == ["release-ticket-approved", "release-review"]
    assert result[0]["tags"] == ["audit", "tickets"]
    assert result[0]["source"]["excerpt"] == "Tickets need approval."


def test_decomposition_defaults_policy_id_and_rejects_duplicate_slugs() -> None:
    """An omitted policy ID uses the invocation ID; duplicate generated IDs fail the call."""
    request = PolicyCreateRequest(policy_text="A rule.")
    rule = {"rule_id": "A rule", "description": "A rule", "excerpt": "A rule.", "inferred_tags": []}
    with patch("src.policy.creation.run_signature", return_value=Prediction(rules=[rule])):
        result = decompose_policy(request, InvocationContext("invocation-id"), None)
    assert result[0]["id"] == "invocation-id-a-rule"
    with patch("src.policy.creation.run_signature", return_value=Prediction(rules=[rule, rule])):
        with pytest.raises(PolicyError) as exc:
            decompose_policy(request, InvocationContext("invocation-id"), None)
    assert exc.value.errors[0].code == "DUPLICATE_CONTROL_ID"


@pytest.mark.parametrize(
    "rules,code",
    [
        ([], "NO_NORMATIVE_RULES"),
        ([{"rule_id": "a", "description": "d", "excerpt": "invented", "inferred_tags": []}], "INVALID_POLICY_EXCERPT"),
    ],
)
def test_decomposition_fails_closed_on_empty_rules_or_invented_excerpts(rules: list[dict[str, Any]], code: str) -> None:
    """An empty decomposition or fabricated excerpt yields no constructed controls."""
    request = PolicyCreateRequest(policy_text="Actual policy.")
    with patch("src.policy.creation.run_signature", return_value=Prediction(rules=rules)):
        with pytest.raises(PolicyError) as exc:
            decompose_policy(request, InvocationContext("123"), None)
    assert exc.value.errors[0].code == code


def test_decomposition_accepts_whitespace_normalized_excerpt() -> None:
    """Wrapped Markdown lines in policy_text still match unwrapped LLM excerpts."""
    request = PolicyCreateRequest(policy_text="1. **Rule**: Every open PR\n   must reference a Jira key.")
    rule = {
        "rule_id": "pr-key",
        "description": "PR key",
        "excerpt": "Every open PR must reference a Jira key.",
        "inferred_tags": [],
    }
    with patch("src.policy.creation.run_signature", return_value=Prediction(rules=[rule])):
        result = decompose_policy(request, InvocationContext("123"), None)
    assert len(result) == 1


def test_declaration_sweep_reports_all_missing_trial_values(
    policy_config: PolicyConfig, reference_control_dict: dict[str, Any]
) -> None:
    """Missing trial values for every affected rule are collected before evidence access."""
    parameters = reference_control_dict["parameters"]
    for parameter in parameters.values():
        parameter.pop("construction_value", None)
    evidence = draft_evidence(reference_control_dict)
    prediction = Prediction(parameters=parameters, evidence=evidence)
    rules = [{"id": "first"}, {"id": "second"}]
    request = PolicyCreateRequest(policy_text="policy", trial_attempts=1)
    with patch("src.policy.creation.run_signature", return_value=prediction):
        with pytest.raises(PolicyError) as exc:
            collect_declarations(rules, request, InvocationContext("123"), policy_config, None)
    assert {(error.control_id, error.parameter) for error in exc.value.errors} == {
        ("first", "repository"),
        ("first", "project"),
        ("second", "repository"),
        ("second", "project"),
    }


def test_declaration_sweep_rejects_changes_to_shared_parameter(
    policy_config: PolicyConfig, reference_control_dict: dict[str, Any]
) -> None:
    """A later rule cannot change a shared declaration already accepted for another rule."""
    first = reference_control_dict["parameters"]
    second = {name: dict(value) for name, value in first.items()}
    second["repository"]["value_schema"] = {"type": "number"}
    second["repository"].pop("construction_value", None)
    evidence = draft_evidence(reference_control_dict)
    predictions = [Prediction(parameters=first, evidence=evidence), Prediction(parameters=second, evidence=evidence)]
    request = PolicyCreateRequest(policy_text="policy", trial_attempts=0)
    with patch("src.policy.creation.run_signature", side_effect=predictions):
        with pytest.raises(PolicyError) as exc:
            collect_declarations(
                [{"id": "first"}, {"id": "second"}], request, InvocationContext("123"), policy_config, None
            )
    assert exc.value.errors[0].code == "PARAMETER_CONFLICT"


def test_declaration_sweep_rejects_unrepresentable_rule(policy_config: PolicyConfig) -> None:
    """An obligation without usable evidence fails before any external service is started."""
    request = PolicyCreateRequest(policy_text="policy", trial_attempts=0)
    with patch("src.policy.creation.run_signature", return_value=Prediction(parameters={}, evidence=[])):
        with pytest.raises(PolicyError) as exc:
            collect_declarations([{"id": "first"}], request, InvocationContext("123"), policy_config, None)
    assert exc.value.errors[0].code == "INVALID_DECLARATION"


def test_declaration_sweep_rejects_non_allowlisted_tool_before_launch(
    policy_config: PolicyConfig, reference_control_dict: dict[str, Any], mcp_servers: dict[str, Any]
) -> None:
    """Trusted profiles do not override a deployment's explicit server allowlist."""
    mcp_servers["reference"].allowed_tools = []
    prediction = Prediction(
        parameters=reference_control_dict["parameters"], evidence=draft_evidence(reference_control_dict)
    )
    request = PolicyCreateRequest(policy_text="policy", trial_attempts=0)
    with patch("src.policy.creation.run_signature", return_value=prediction):
        with pytest.raises(PolicyError) as exc:
            collect_declarations([{"id": "first"}], request, InvocationContext("123"), policy_config, None, mcp_servers)
    assert exc.value.errors[0].code == "INVALID_DECLARATION"


def test_synthetic_reference_cases_validate(reference_control: ControlDefinition) -> None:
    """The embedded reference selection and criterion cases run with no external calls."""
    validate_synthetic_tests(reference_control, lambda: None)


def test_synthetic_wrong_expected_verdict_fails(reference_control: ControlDefinition) -> None:
    """A mismatched embedded criterion result rejects control construction."""
    reference_control.test_cases.criterion_tests[0].expected_state = "NON_COMPLIANT"
    with pytest.raises(PolicyError) as exc:
        validate_synthetic_tests(reference_control, lambda: None)
    assert exc.value.errors[0].code == "SYNTHETIC_TEST_FAILED"


def test_synthetic_invalid_parameter_is_rejected(reference_control: ControlDefinition) -> None:
    """Synthetic cases must not bypass declared parameter schemas."""
    reference_control.test_cases.criterion_tests[0].parameters = {"repository": 7}
    with pytest.raises(PolicyError) as exc:
        validate_synthetic_tests(reference_control, lambda: None)
    assert exc.value.errors[0].code == "SYNTHETIC_TEST_FAILED"


@pytest.mark.parametrize("valid_expression", [True, False])
def test_creation_without_trials_validates_and_returns_complete_control(
    policy_config: PolicyConfig, reference_control_dict: dict[str, Any], valid_expression: bool
) -> None:
    """A no-trial request validates embedded tests without opening an evidence connection."""
    import asyncio

    control = reference_control_dict
    if not valid_expression:
        control["evidence"][0]["complete_when"] = "true"
    predictions = [
        Prediction(
            rules=[
                {
                    "rule_id": "approved-ticket",
                    "description": control["description"],
                    "excerpt": control["source"]["excerpt"],
                    "inferred_tags": [],
                }
            ]
        ),
        Prediction(parameters=control["parameters"], evidence=draft_evidence(control)),
        completeness_prediction(control),
        selection_prediction(control),
        Prediction(criterion=control["criterion"], criterion_tests=control["test_cases"]["criterion_tests"]),
    ]
    request = PolicyCreateRequest(policy_text=control["source"]["excerpt"], policy_id="reference", trial_attempts=0)

    def no_collector() -> Any:
        raise AssertionError("No MCP connection should be created")

    with patch("src.policy.creation.run_signature", side_effect=predictions):
        result = asyncio.run(create_controls(request, InvocationContext("123"), policy_config, no_collector, None))
    if not valid_expression:
        assert not result.controls and result.errors[0].code == "SYNTHETIC_TEST_FAILED"
        assert "completeness" in result.errors[0].message
        return
    assert not result.errors and len(result.controls) == 1
    assert result.controls[0].id == "reference-approved-ticket"
    assert result.controls[0].creation_check.trial == "skipped"
    assert len(result.controls[0].test_cases.completeness_tests) == 4


@pytest.mark.parametrize("second_valid", [True, False])
def test_multi_rule_creation_is_atomic(
    policy_config: PolicyConfig, reference_control_dict: dict[str, Any], second_valid: bool
) -> None:
    """Multiple rules produce separate controls or fail without returning partial controls."""
    import asyncio

    control = reference_control_dict
    excerpt = control["source"]["excerpt"]
    rules = [
        {"rule_id": rule_id, "description": control["description"], "excerpt": excerpt, "inferred_tags": []}
        for rule_id in ("first", "second")
    ]
    declarations = Prediction(parameters=control["parameters"], evidence=draft_evidence(control))
    completeness = completeness_prediction(control)
    selection = selection_prediction(control)
    criterion = Prediction(criterion=control["criterion"], criterion_tests=control["test_cases"]["criterion_tests"])
    invalid = Prediction(criterion={"mode": "unknown"}, criterion_tests=[])
    predictions = [
        Prediction(rules=rules),
        declarations,
        declarations,
        completeness,
        selection,
        criterion,
        completeness,
        selection,
        criterion if second_valid else invalid,
    ]
    request = PolicyCreateRequest(policy_text=excerpt, policy_id="reference", trial_attempts=0)
    with patch("src.policy.creation.run_signature", side_effect=predictions):
        result = asyncio.run(create_controls(request, InvocationContext("123"), policy_config, lambda: None, None))
    if second_valid:
        assert not result.errors and {item.id for item in result.controls} == {"reference-first", "reference-second"}
    else:
        assert not result.controls and result.errors[0].code == "INVALID_CONTROL"


@pytest.mark.parametrize("authoring_succeeds", [True, False])
def test_creation_with_live_trial_uses_fake_evidence(
    policy_config: PolicyConfig,
    reference_control_dict: dict[str, Any],
    mcp_servers: dict[str, Any],
    authoring_succeeds: bool,
) -> None:
    """A live trial validates the generated selection and criterion using read-only evidence."""
    import asyncio

    from src.policy.evidence import EvidenceCollector
    from src.policy.trace import build_trace
    from tests.policy.fake_mcp_server import reference_payloads

    control = reference_control_dict
    control["evidence"][0]["trace_redact_paths"] = ["/items/0/url"]
    predictions = [
        Prediction(
            rules=[
                {
                    "rule_id": "approved-ticket",
                    "description": control["description"],
                    "excerpt": control["source"]["excerpt"],
                    "inferred_tags": [],
                }
            ]
        ),
        Prediction(parameters=control["parameters"], evidence=draft_evidence(control)),
        Prediction(done=True, query=""),
        completeness_prediction(control) if authoring_succeeds else RuntimeError("authoring failed"),
        selection_prediction(control),
        Prediction(criterion=control["criterion"], criterion_tests=control["test_cases"]["criterion_tests"]),
    ]
    request = PolicyCreateRequest(policy_text=control["source"]["excerpt"], policy_id="reference", trial_attempts=1)

    def server(config: Any) -> FakeMCPServer:
        payloads = reference_payloads()
        payloads["reference_prs"]["password"] = "private"  # pragma: allowlist secret
        return FakeMCPServer(config, payloads=payloads)

    def factory() -> EvidenceCollector:
        return EvidenceCollector(policy_config, mcp_servers, server)

    ctx = InvocationContext("123")
    mcp_servers["unused"] = mcp_servers["reference"].model_copy(update={"name": "unused"})
    policy_config.evidence_tools["unused"] = ["reference_prs"]
    with patch("src.policy.creation.run_signature", side_effect=predictions) as model:
        result = asyncio.run(create_controls(request, ctx, policy_config, factory, None, mcp_servers))
    if authoring_succeeds:
        assert not result.errors and result.controls[0].creation_check.trial == "passed"
        assert result.controls[0].creation_check.criterion_executed
    else:
        assert result.errors[0].code == "CREATION_FAILED" and not result.controls
    metadata = model.call_args_list[3].kwargs["tool_metadata"]
    assert set(metadata) == {"prs", "issues"} and "inputSchema" in metadata["prs"]
    trace = build_trace(ctx)
    evidence = [stage.output["prs"] for stage in trace.stages if stage.name == "evidence"]
    assert len(evidence) == 1
    assert evidence[0]["password"] == "[REDACTED]"
    assert evidence[0]["items"][0]["url"] == ("[REDACTED]" if authoring_succeeds else "https://example.test/pr/101")
    assert [server.config.name for server in FakeMCPServer.registry] == ["reference"]
    assert FakeMCPServer.total_calls() == 2


@pytest.mark.parametrize("attempts", [0, 1, 2])
def test_creation_semantic_trials_use_only_declared_subject_projection(
    policy_config: PolicyConfig, reference_control_dict: dict[str, Any], mcp_servers: dict[str, Any], attempts: int
) -> None:
    """Synthetic and live semantic tests receive only the declared projected field."""
    import asyncio

    from src.policy.evidence import EvidenceCollector
    from tests.policy.fake_mcp_server import FakeMCPServer

    control = reference_control_dict
    criterion_data = {
        "mode": "llm",
        "condition": "Approved ticket",
        "deterministic_insufficiency": "Meaning required",
        "subject_paths": ["/ticket_status"],
        "violation_message": "Fix {descriptive_id}",
    }
    predictions = [
        Prediction(
            rules=[
                {
                    "rule_id": "approved-ticket",
                    "description": control["description"],
                    "excerpt": control["source"]["excerpt"],
                    "inferred_tags": [],
                }
            ]
        ),
        Prediction(parameters=control["parameters"], evidence=draft_evidence(control)),
    ]
    if attempts:
        predictions.append(Prediction(done=True, query=""))
    predictions.extend(
        [
            completeness_prediction(control),
            selection_prediction(control),
            Prediction(criterion=criterion_data, criterion_tests=control["test_cases"]["criterion_tests"]),
        ]
    )
    projections: list[dict[str, Any]] = []

    def semantic(lm: Any, signature: Any, **kwargs: Any) -> Prediction:
        projections.append(kwargs["subject"])
        return Prediction(
            subject_ref_result=kwargs["subject_ref"], verdict=kwargs["subject"]["/ticket_status"] == "Approved"
        )

    def collector() -> EvidenceCollector:
        return EvidenceCollector(policy_config, mcp_servers, FakeMCPServer)

    request = PolicyCreateRequest(
        policy_text=control["source"]["excerpt"], policy_id="reference", trial_attempts=attempts
    )
    with (
        patch("src.policy.creation.run_signature", side_effect=predictions),
        patch("src.policy.semantic.run_signature", side_effect=semantic),
    ):
        result = asyncio.run(create_controls(request, InvocationContext("123"), policy_config, collector, None))
    assert result.controls and not result.errors
    assert len(projections) == (5 if attempts else 2)
    assert all(set(projection) == {"/ticket_status"} for projection in projections)


def test_creation_stops_retrying_after_required_server_outage(
    policy_config: PolicyConfig, reference_control_dict: dict[str, Any], mcp_servers: dict[str, Any]
) -> None:
    """An unavailable required server stops discovery and repair without releasing controls."""
    import asyncio

    from src.policy.evidence import EvidenceCollector
    from tests.policy.fake_mcp_server import FakeMCPServer

    control = reference_control_dict
    predictions = [
        Prediction(
            rules=[
                {
                    "rule_id": "approved-ticket",
                    "description": control["description"],
                    "excerpt": control["source"]["excerpt"],
                    "inferred_tags": [],
                }
            ]
        ),
        Prediction(parameters=control["parameters"], evidence=draft_evidence(control)),
    ]
    request = PolicyCreateRequest(policy_text=control["source"]["excerpt"], policy_id="reference", trial_attempts=3)

    def server(config: Any) -> FakeMCPServer:
        return FakeMCPServer(config, fail_calls={"reference_prs": "timeout"})

    def collector() -> EvidenceCollector:
        return EvidenceCollector(policy_config, mcp_servers, server)

    with patch("src.policy.creation.run_signature", side_effect=predictions) as model:
        result = asyncio.run(create_controls(request, InvocationContext("123"), policy_config, collector, None))
    assert not result.controls and result.errors[0].code == "MCP_SERVER_UNAVAILABLE"
    assert model.call_count == 2


def test_creation_model_failure_returns_structured_error(policy_config: PolicyConfig) -> None:
    """A provider exception fails closed without leaking its message or partial controls."""
    import asyncio

    request = PolicyCreateRequest(policy_text="A policy.", trial_attempts=0)
    ctx = InvocationContext("123")
    with patch("src.policy.creation.run_signature", side_effect=RuntimeError("sensitive provider detail")):
        result = asyncio.run(create_controls(request, ctx, policy_config, lambda: None, None))
    assert result.controls == [] and result.invocation_id == "123"
    assert result.errors[0].code == "CREATION_FAILED"
    assert "sensitive provider detail" not in result.errors[0].message
    assert "sensitive provider detail" not in str(ctx.stages)


def test_failed_trial_retries_parameter_stage_and_reuses_evidence(
    policy_config: PolicyConfig, reference_control_dict: dict[str, Any], mcp_servers: dict[str, Any]
) -> None:
    """A retry starts at declarations and reuses identical cached tool responses."""
    import asyncio
    import copy

    from src.policy.evidence import EvidenceCollector
    from tests.policy.fake_mcp_server import FakeMCPServer

    control = reference_control_dict
    bad_tests = copy.deepcopy(control["test_cases"]["criterion_tests"])
    bad_tests[0]["expected_state"] = "NON_COMPLIANT"
    decomposition = Prediction(
        rules=[
            {
                "rule_id": "approved-ticket",
                "description": control["description"],
                "excerpt": control["source"]["excerpt"],
                "inferred_tags": [],
            }
        ]
    )
    declarations = Prediction(parameters=control["parameters"], evidence=draft_evidence(control))
    completeness = completeness_prediction(control)
    selection = selection_prediction(control)
    invalid = Prediction(criterion=control["criterion"], criterion_tests=bad_tests)
    valid = Prediction(criterion=control["criterion"], criterion_tests=control["test_cases"]["criterion_tests"])
    predictions = [
        decomposition,
        declarations,
        Prediction(done=True, query=""),
        completeness,
        selection,
        invalid,
        declarations,
        Prediction(done=True, query=""),
        completeness,
        selection,
        valid,
    ]
    request = PolicyCreateRequest(policy_text=control["source"]["excerpt"], policy_id="reference", trial_attempts=2)

    def factory() -> EvidenceCollector:
        return EvidenceCollector(policy_config, mcp_servers, FakeMCPServer)

    ctx = InvocationContext("123")
    with patch("src.policy.creation.run_signature", side_effect=predictions) as runner:
        result = asyncio.run(create_controls(request, ctx, policy_config, factory, None))
    assert len(result.controls) == 1 and not result.errors
    assert FakeMCPServer.total_calls() == 2
    assert runner.call_args_list[6].kwargs["feedback"]
    assert set(runner.call_args_list[6].kwargs["tool_metadata"]["reference"]) == {"reference_prs", "reference_issues"}
    evidence_outputs = [stage.output for stage in ctx.stages if stage.name == "evidence" and stage.output]
    assert len(evidence_outputs) == 1
