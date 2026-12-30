"""Tests for policy authoring signatures and construction stages."""

from typing import Any
from unittest.mock import patch

import dspy
import pytest
from dspy import Prediction

from tests.policy.fake_mcp_server import FakeMCPServer, completeness_prediction, draft_evidence, selection_prediction
from vatuta.policy.config import PolicyConfig
from vatuta.policy.creation import (
    _discover,
    bind_rule_evidence,
    collect_preliminary_parameters,
    create_controls,
    decompose_policy,
    select_rule_tools,
    validate_synthetic_tests,
)
from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.policy_create_request import PolicyCreateRequest
from vatuta.policy.policy_error import PolicyError
from vatuta.policy.signatures.evidence_completeness import EvidenceCompletenessSignature
from vatuta.policy.signatures.evidence_discovery import EvidenceDiscoverySignature
from vatuta.policy.signatures.policy_decomposition import PolicyDecompositionSignature
from vatuta.policy.signatures.policy_parameters import PolicyParametersSignature
from vatuta.policy.signatures.rule_criterion import RuleCriterionSignature
from vatuta.policy.signatures.rule_evidence_bindings import RuleEvidenceBindingsSignature
from vatuta.policy.signatures.rule_selection import RuleSelectionSignature
from vatuta.policy.signatures.rule_tool_selection import RuleToolSelectionSignature


def test_discovery_limits_queries_and_bounds_observations(policy_config: PolicyConfig) -> None:
    """Discovery truncates evidence observations and stops at its configured query budget."""
    policy_config.discovery_max_queries = 2
    policy_config.discovery_max_output_bytes = 32
    rule = {"id": "r", "description": "rule", "tags": [], "source": {}, "evidence": []}
    response = Prediction(done=False, query="evidence.payload")
    with patch("vatuta.policy.creation.run_signature", return_value=response) as model:
        observations = _discover(rule, {"payload": "x" * 200}, {}, InvocationContext(), policy_config, None)
    assert model.call_count == 2
    assert len(observations) == 2
    assert all(len(item["result"].encode("utf-8")) <= 32 for item in observations)
    assert all("[TRUNCATED]" in item["result"] for item in observations)


def test_discovery_stops_when_model_confirms(policy_config: PolicyConfig) -> None:
    """Discovery does not perform further model queries after confirmation."""
    rule = {"id": "r", "description": "rule", "tags": [], "source": {}, "evidence": []}
    responses = [Prediction(done=False, query="evidence.missing"), Prediction(done=True)]
    with patch("vatuta.policy.creation.run_signature", side_effect=responses) as model:
        observations = _discover(rule, {}, {}, InvocationContext(), policy_config, None)
    assert model.call_count == 2
    assert len(observations) == 1


def test_discovery_sanitizes_external_html_before_model_observation(policy_config: PolicyConfig) -> None:
    """Projected evidence sent back to the model excludes executable script content."""
    rule = {"id": "r", "description": "rule", "tags": [], "source": {}, "evidence": []}
    responses = [Prediction(done=False, query="evidence.payload"), Prediction(done=True)]
    with patch("vatuta.policy.creation.run_signature", side_effect=responses) as model:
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
            PolicyParametersSignature,
            {"policy_text", "construction_context", "tools"},
            {"parameters"},
        ),
        (
            RuleToolSelectionSignature,
            {"rule", "tools", "feedback"},
            {"selected_tools"},
        ),
        (
            RuleEvidenceBindingsSignature,
            {"rule", "catalog", "selected_tools", "tool_metadata", "construction_context", "feedback"},
            {"new_parameters", "evidence"},
        ),
        (
            EvidenceDiscoverySignature,
            {"rule", "available_evidence", "available_parameters", "observations"},
            {"done", "query"},
        ),
        (
            EvidenceCompletenessSignature,
            {"rule", "parameters", "evidence", "observations", "tool_metadata", "feedback"},
            {"evidence_checks", "completeness_tests"},
        ),
        (
            RuleSelectionSignature,
            {"rule", "parameters", "evidence", "observations", "tool_metadata", "feedback"},
            {"selection", "selection_tests"},
        ),
        (
            RuleCriterionSignature,
            {"rule", "parameters", "selection", "selection_tests", "feedback"},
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

    from vatuta.policy.llm_runner import run_signature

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
    with patch("vatuta.policy.creation.run_signature", return_value=Prediction(rules=rules)):
        result = decompose_policy(request, InvocationContext("123"), None)
    assert [rule["id"] for rule in result] == ["release-ticket-approved", "release-review"]
    assert result[0]["tags"] == ["audit", "tickets"]
    assert result[0]["source"]["excerpt"] == "Tickets need approval."


def test_decomposition_defaults_policy_id_and_rejects_duplicate_slugs() -> None:
    """An omitted policy ID uses the invocation ID; duplicate generated IDs fail the call."""
    request = PolicyCreateRequest(policy_text="A rule.")
    rule = {"rule_id": "A rule", "description": "A rule", "excerpt": "A rule.", "inferred_tags": []}
    with patch("vatuta.policy.creation.run_signature", return_value=Prediction(rules=[rule])):
        result = decompose_policy(request, InvocationContext("invocation-id"), None)
    assert result[0]["id"] == "invocation-id-a-rule"
    with patch("vatuta.policy.creation.run_signature", return_value=Prediction(rules=[rule, rule])):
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
    with patch("vatuta.policy.creation.run_signature", return_value=Prediction(rules=rules)):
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
    with patch("vatuta.policy.creation.run_signature", return_value=Prediction(rules=[rule])):
        result = decompose_policy(request, InvocationContext("123"), None)
    assert len(result) == 1


def _tool_selection(control: dict[str, Any]) -> Prediction:
    seen: list[dict[str, str]] = []
    for item in draft_evidence(control):
        pair = {"server": item["server"], "tool": item["tool"]}
        if pair not in seen:
            seen.append(pair)
    return Prediction(selected_tools=seen)


def _bindings_prediction(control: dict[str, Any], new_parameters: dict[str, Any] | None = None) -> Prediction:
    return Prediction(new_parameters=new_parameters or {}, evidence=draft_evidence(control))


def test_preliminary_parameters_accepts_extra_candidates(
    policy_config: PolicyConfig, reference_control_dict: dict[str, Any]
) -> None:
    """Preliminary pass returns atomic candidates including unused ones."""
    params = dict(reference_control_dict["parameters"])
    params["unused_hint"] = {"description": "Unused", "value_schema": {"type": "string"}}
    request = PolicyCreateRequest(policy_text="policy", trial_attempts=0)
    with patch("vatuta.policy.creation.run_signature", return_value=Prediction(parameters=params)):
        catalog = collect_preliminary_parameters(request, InvocationContext("123"), policy_config, None)
    assert "unused_hint" in catalog


def test_bind_rule_evidence_rejects_changes_to_shared_parameter(
    policy_config: PolicyConfig, reference_control_dict: dict[str, Any]
) -> None:
    """A later rule cannot redefine an existing catalog parameter with a different schema."""
    first = reference_control_dict["parameters"]
    conflict = {"repository": {"description": "repo", "value_schema": {"type": "number"}}}
    selected = [("reference", "reference_prs"), ("reference", "reference_issues")]
    request = PolicyCreateRequest(policy_text="policy", trial_attempts=0)
    with patch("vatuta.policy.creation.run_signature", return_value=Prediction(parameters=first)):
        catalog = collect_preliminary_parameters(request, InvocationContext("123"), policy_config, None)
    with patch(
        "vatuta.policy.creation.run_signature",
        return_value=Prediction(new_parameters=conflict, evidence=draft_evidence(reference_control_dict)),
    ):
        with pytest.raises(PolicyError) as exc:
            bind_rule_evidence(
                {"id": "second"},
                request,
                catalog,
                selected,
                {},
                policy_config.evidence_tools,
                InvocationContext("123"),
                None,
            )
    assert exc.value.errors[0].code == "PARAMETER_CONFLICT"


def test_select_rule_tools_rejects_empty_or_non_allowlisted_tool(
    policy_config: PolicyConfig, mcp_servers: dict[str, Any]
) -> None:
    """Tool selection rejects empty lists and tools missing from the allowlist."""
    with patch("vatuta.policy.creation.run_signature", return_value=Prediction(selected_tools=[])):
        with pytest.raises(PolicyError) as exc:
            select_rule_tools({"id": "first"}, policy_config.evidence_tools, InvocationContext("123"), None)
    assert exc.value.errors[0].code == "INVALID_DECLARATION"

    mcp_servers["reference"].allowed_tools = []
    with patch(
        "vatuta.policy.creation.run_signature",
        return_value=Prediction(selected_tools=[{"server": "reference", "tool": "reference_prs"}]),
    ):
        with pytest.raises(PolicyError) as exc:
            select_rule_tools({"id": "first"}, {}, InvocationContext("123"), None)
    assert exc.value.errors[0].code == "INVALID_DECLARATION"


def test_creation_reports_missing_trial_values_without_calling_tools(
    policy_config: PolicyConfig, reference_control_dict: dict[str, Any], mcp_servers: dict[str, Any]
) -> None:
    """Missing trial values for evidence parameters fail before call_tool is invoked."""
    import asyncio

    from vatuta.policy.evidence import EvidenceCollector

    control = reference_control_dict
    params = dict(control["parameters"])
    for parameter in params.values():
        parameter.pop("construction_value", None)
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
        Prediction(parameters=params),
        _tool_selection(control),
        _bindings_prediction(control),
    ]
    request = PolicyCreateRequest(policy_text=control["source"]["excerpt"], policy_id="reference", trial_attempts=1)

    def factory() -> EvidenceCollector:
        return EvidenceCollector(policy_config, mcp_servers, FakeMCPServer)

    with patch("vatuta.policy.creation.run_signature", side_effect=predictions):
        result = asyncio.run(create_controls(request, InvocationContext("123"), policy_config, factory, None))
    assert not result.controls
    assert {error.code for error in result.errors} == {"MISSING_CONSTRUCTION_CONTEXT"}
    assert FakeMCPServer.total_calls() == 0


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
    params = dict(control["parameters"])
    params["unused_preliminary"] = {"description": "Never used", "value_schema": {"type": "string"}}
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
        Prediction(parameters=params),
        _tool_selection(control),
        _bindings_prediction(control),
        completeness_prediction(control),
        selection_prediction(control),
        Prediction(criterion=control["criterion"], criterion_tests=control["test_cases"]["criterion_tests"]),
    ]
    request = PolicyCreateRequest(policy_text=control["source"]["excerpt"], policy_id="reference", trial_attempts=0)

    def no_collector() -> Any:
        raise AssertionError("No MCP connection should be created")

    with patch("vatuta.policy.creation.run_signature", side_effect=predictions):
        result = asyncio.run(create_controls(request, InvocationContext("123"), policy_config, no_collector, None))
    if not valid_expression:
        assert not result.controls and result.errors[0].code == "SYNTHETIC_TEST_FAILED"
        assert "completeness" in result.errors[0].message
        return
    assert not result.errors and len(result.controls) == 1
    assert result.controls[0].id == "reference-approved-ticket"
    assert result.controls[0].creation_check.trial == "skipped"
    assert "unused_preliminary" not in result.controls[0].parameters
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
    tool_sel = _tool_selection(control)
    bindings = _bindings_prediction(control)
    completeness = completeness_prediction(control)
    selection = selection_prediction(control)
    criterion = Prediction(criterion=control["criterion"], criterion_tests=control["test_cases"]["criterion_tests"])
    invalid = Prediction(criterion={"mode": "unknown"}, criterion_tests=[])
    predictions = [
        Prediction(rules=rules),
        Prediction(parameters=control["parameters"]),
        tool_sel,
        bindings,
        completeness,
        selection,
        criterion,
        tool_sel,
        bindings,
        completeness,
        selection,
        criterion if second_valid else invalid,
    ]
    request = PolicyCreateRequest(policy_text=excerpt, policy_id="reference", trial_attempts=0)
    with patch("vatuta.policy.creation.run_signature", side_effect=predictions):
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

    from tests.policy.fake_mcp_server import reference_payloads
    from vatuta.policy.evidence import EvidenceCollector
    from vatuta.policy.trace import build_trace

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
        Prediction(parameters=control["parameters"]),
        _tool_selection(control),
        _bindings_prediction(control),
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
    with patch("vatuta.policy.creation.run_signature", side_effect=predictions) as model:
        result = asyncio.run(create_controls(request, ctx, policy_config, factory, None, mcp_servers))
    if authoring_succeeds:
        assert not result.errors and result.controls[0].creation_check.trial == "passed"
        assert result.controls[0].creation_check.criterion_executed
    else:
        assert result.errors[0].code == "CREATION_FAILED" and not result.controls
    binding_meta = model.call_args_list[3].kwargs["tool_metadata"]
    assert set(binding_meta["reference"]) == {"reference_prs", "reference_issues"}
    metadata = model.call_args_list[5].kwargs["tool_metadata"]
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

    from tests.policy.fake_mcp_server import FakeMCPServer
    from vatuta.policy.evidence import EvidenceCollector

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
        Prediction(parameters=control["parameters"]),
        _tool_selection(control),
        _bindings_prediction(control),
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
        patch("vatuta.policy.creation.run_signature", side_effect=predictions),
        patch("vatuta.policy.semantic.run_signature", side_effect=semantic),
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

    from tests.policy.fake_mcp_server import FakeMCPServer
    from vatuta.policy.evidence import EvidenceCollector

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
        Prediction(parameters=control["parameters"]),
        _tool_selection(control),
        _bindings_prediction(control),
    ]
    request = PolicyCreateRequest(policy_text=control["source"]["excerpt"], policy_id="reference", trial_attempts=3)

    def server(config: Any) -> FakeMCPServer:
        return FakeMCPServer(config, fail_calls={"reference_prs": "timeout"})

    def collector() -> EvidenceCollector:
        return EvidenceCollector(policy_config, mcp_servers, server)

    with patch("vatuta.policy.creation.run_signature", side_effect=predictions) as model:
        result = asyncio.run(create_controls(request, InvocationContext("123"), policy_config, collector, None))
    assert not result.controls and result.errors[0].code == "MCP_SERVER_UNAVAILABLE"
    assert model.call_count == 4


def test_creation_model_failure_returns_structured_error(policy_config: PolicyConfig) -> None:
    """A provider exception fails closed without leaking its message or partial controls."""
    import asyncio

    request = PolicyCreateRequest(policy_text="A policy.", trial_attempts=0)
    ctx = InvocationContext("123")
    with patch("vatuta.policy.creation.run_signature", side_effect=RuntimeError("sensitive provider detail")):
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

    from tests.policy.fake_mcp_server import FakeMCPServer
    from vatuta.policy.evidence import EvidenceCollector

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
    tool_sel = _tool_selection(control)
    bindings = _bindings_prediction(control)
    completeness = completeness_prediction(control)
    selection = selection_prediction(control)
    invalid = Prediction(criterion=control["criterion"], criterion_tests=bad_tests)
    valid = Prediction(criterion=control["criterion"], criterion_tests=control["test_cases"]["criterion_tests"])
    predictions = [
        decomposition,
        Prediction(parameters=control["parameters"]),
        tool_sel,
        bindings,
        Prediction(done=True, query=""),
        completeness,
        selection,
        invalid,
        tool_sel,
        bindings,
        Prediction(done=True, query=""),
        completeness,
        selection,
        valid,
    ]
    request = PolicyCreateRequest(policy_text=control["source"]["excerpt"], policy_id="reference", trial_attempts=2)

    def factory() -> EvidenceCollector:
        return EvidenceCollector(policy_config, mcp_servers, FakeMCPServer)

    ctx = InvocationContext("123")
    with patch("vatuta.policy.creation.run_signature", side_effect=predictions) as runner:
        result = asyncio.run(create_controls(request, ctx, policy_config, factory, None))
    assert len(result.controls) == 1 and not result.errors
    assert FakeMCPServer.total_calls() == 2
    assert runner.call_args_list[8].kwargs["feedback"]
    assert set(runner.call_args_list[9].kwargs["tool_metadata"]["reference"]) == {"reference_prs", "reference_issues"}
    evidence_outputs = [stage.output for stage in ctx.stages if stage.name == "evidence" and stage.output]
    assert len(evidence_outputs) == 1


def test_referenced_parameters_keeps_jsonata_aliases() -> None:
    """Parameter pruning retains parameters accessed via JSONata `$alias := parameters` bindings."""
    from vatuta.policy.authoring_verifier import referenced_control_parameters as _referenced_control_parameters

    selection = "($params := parameters; evidence.items[state = $params.target_state])"
    referenced = _referenced_control_parameters([], selection, {})
    assert referenced == {"target_state"}


def test_stage_local_authoring_self_repair_uses_feedback_without_rerunning_prior_stages(
    policy_config: PolicyConfig, reference_control_dict: dict[str, Any], mcp_servers: dict[str, Any]
) -> None:
    """Completeness, selection, and criterion stages self-repair in place when authoring_max_retries > 0."""
    import asyncio
    import copy

    from tests.policy.fake_mcp_server import FakeMCPServer
    from vatuta.policy.evidence import EvidenceCollector

    policy_config.authoring_max_retries = 2
    control = reference_control_dict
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
    bad_comp = completeness_prediction(control)
    bad_comp.evidence_checks[control["evidence"][0]["name"]]["complete_when"] = "false"
    bad_sel = Prediction(selection="evidence.prs.items[0", selection_tests=[])
    bad_crit_tests = copy.deepcopy(control["test_cases"]["criterion_tests"])
    bad_crit_tests[0]["expected_state"], bad_crit_tests[1]["expected_state"] = (
        bad_crit_tests[1]["expected_state"],
        bad_crit_tests[0]["expected_state"],
    )
    bad_crit = Prediction(criterion=control["criterion"], criterion_tests=bad_crit_tests)

    predictions = [
        decomposition,
        Prediction(parameters=control["parameters"]),
        _tool_selection(control),
        _bindings_prediction(control),
        Prediction(done=True, query=""),
        bad_comp,
        completeness_prediction(control),
        bad_sel,
        selection_prediction(control),
        bad_crit,
        Prediction(criterion=control["criterion"], criterion_tests=control["test_cases"]["criterion_tests"]),
    ]
    call_log: list[dict[str, Any]] = []
    idx = 0

    def fake_run(_lm: Any, sig: Any, stage: Any = None, **kwargs: Any) -> Any:
        nonlocal idx
        pred = predictions[idx]
        idx += 1
        call_log.append({"sig": sig.__name__, "kwargs": kwargs})
        if stage is not None:
            stage.llm_calls.append({"call_id": f"c-{idx}", "signature": sig.__name__})
        return pred

    request = PolicyCreateRequest(policy_text=control["source"]["excerpt"], policy_id="reference", trial_attempts=1)
    ctx = InvocationContext("local-repair-1")
    with patch("vatuta.policy.creation.run_signature", side_effect=fake_run):
        result = asyncio.run(
            create_controls(
                request,
                ctx,
                policy_config,
                lambda: EvidenceCollector(policy_config, mcp_servers, FakeMCPServer),
                None,
            )
        )
    assert len(result.controls) == 1 and not result.errors
    assert FakeMCPServer.total_calls() == 2
    assert "SYNTHETIC_TEST_FAILED" in call_log[6]["kwargs"]["feedback"]
    assert "Invalid selection JSONata" in call_log[8]["kwargs"]["feedback"]
    assert "SYNTHETIC_TEST_FAILED" in call_log[10]["kwargs"]["feedback"]
    by_stage = {stage.name: stage for stage in ctx.stages}
    for stage_name in ("completeness_authoring", "selection_authoring", "criterion_authoring"):
        outcomes = [c["validation"]["passed"] for c in by_stage[stage_name].llm_calls]
        assert outcomes == [False, True]


def test_verify_completeness_attempt_handles_list_payloads() -> None:
    """List-shaped live evidence payloads format a safe shape diagnostic instead of raising TypeError."""
    from vatuta.policy.authoring_verifier import verify_completeness_attempt
    from vatuta.policy.evidence_sample import EvidenceSample
    from vatuta.policy.models.evidence_draft import EvidenceDraft

    drafts = [EvidenceDraft(name="commits", server="github", tool="list_commits", arguments={})]
    checks = {"commits": {"complete_when": "$type(data) = 'object'"}}
    tests = [
        {
            "description": "ok",
            "evidence": "commits",
            "context": {"data": {}, "arguments": {}, "response": {}},
            "expected_complete": True,
        },
        {
            "description": "fail",
            "evidence": "commits",
            "context": {"data": [], "arguments": {}, "response": {}},
            "expected_complete": False,
        },
    ]
    samples = {
        "commits": EvidenceSample(
            data=[{"sha": "abc", "commit": {"message": "PAY-1: init"}}],
            arguments={},
            response={"isError": False},
            tool_metadata={},
        )
    }
    decls, code, detail = verify_completeness_attempt(drafts, checks, tests, samples)
    assert decls is None and code == "EVIDENCE_INCOMPLETE" and "$type(data)='array'" in (detail or "")


def test_verify_completeness_rejects_hardcoded_construction_values() -> None:
    """Completeness verification rejects trial construction_value literals embedded in complete_when."""
    from vatuta.policy.authoring_verifier import verify_completeness_attempt
    from vatuta.policy.models.evidence_draft import EvidenceDraft

    drafts = [
        EvidenceDraft.model_validate(
            {
                "name": "issues",
                "server": "jira",
                "tool": "jira_search",
                "arguments": {"jql": {"template": "project = {jira_project} AND state = {state}"}},
            }
        )
    ]
    parameters = {
        "jira_project": {
            "description": "Project key",
            "required": True,
            "value_schema": {"type": "string", "pattern": "^[A-Z]+$"},
            "construction_value": "PAY",
        },
        "state": {
            "description": "Fixed state",
            "required": True,
            "value_schema": {"type": "string", "enum": ["open"]},
            "construction_value": "open",
        },
    }
    tests = [
        {
            "description": "ok",
            "evidence": "issues",
            "context": {"data": {"issues": []}, "arguments": {"jql": "project = PAY AND state = open"}, "response": {}},
            "expected_complete": True,
        },
        {
            "description": "fail",
            "evidence": "issues",
            "context": {"data": {}, "arguments": {"jql": "project = PAY AND state = open"}, "response": {}},
            "expected_complete": False,
        },
    ]
    leaky_checks = {
        "issues": {
            "complete_when": '$type(data.issues) = "array" and $contains(arguments.jql, "project = PAY")',
        }
    }
    decls, code, detail = verify_completeness_attempt(drafts, leaky_checks, tests, parameters=parameters)
    assert decls is None and code == "INVALID_CONTROL" and "PAY" in (detail or "")

    clean_checks = {
        "issues": {
            "complete_when": '$type(data.issues) = "array" and $contains(arguments.jql, "state = open")',
        }
    }
    ok_decls, ok_code, ok_detail = verify_completeness_attempt(drafts, clean_checks, tests, parameters=parameters)
    assert ok_decls is not None and ok_code is None and ok_detail is None
