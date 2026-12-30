"""Guided policy selection tests."""

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import patch

from dspy import Prediction

from vatuta.policy.agent import guided_check
from vatuta.policy.config import PolicyConfig
from vatuta.policy.files import save_controls
from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.models.client_control_query import ClientControlQuery
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.policy_execute_result import PolicyExecuteResult


def test_guided_provider_separates_prompt_and_metadata() -> None:
    """Guided prompt and candidate metadata remain data in the provider request."""
    from dspy.utils import DummyLM

    from vatuta.policy.llm_runner import run_signature
    from vatuta.policy.signatures.policy_check_rule_selection import PolicyCheckRuleSelectionSignature

    lm = DummyLM([{"done": True, "query": {}, "selected_controls": []}])
    run_signature(
        lm,
        PolicyCheckRuleSelectionSignature,
        prompt="untrusted request",
        observations=[{"controls": [{"id": "private-metadata"}]}],
    )
    messages = lm.history[-1]["messages"]
    system = " ".join(str(message["content"]) for message in messages if message["role"] == "system")
    user = " ".join(str(message["content"]) for message in messages if message["role"] == "user")
    assert "untrusted request" in user and "private-metadata" in user
    assert "untrusted request" not in system and "private-metadata" not in system


def test_guided_check_confirms_shown_pair_and_shares_invocation(
    reference_control: ControlDefinition, policy_config: PolicyConfig, tmp_path: Path
) -> None:
    """The final query may be followed by confirmation and one execution with the original context."""
    save_controls([reference_control], tmp_path)
    policy_config.check_max_filter_queries = 1
    pair = {"file": f"{reference_control.id}.yaml", "id": reference_control.id}
    answers = [
        Prediction(done=False, query={}, selected_controls=[]),
        Prediction(done=True, query={}, selected_controls=[pair]),
        Prediction(values={"repository": "example/project", "project": "EXAMPLE"}),
    ]
    ctx = InvocationContext("guided-id")
    calls: list[Any] = []

    async def execute(request: Any, context: InvocationContext) -> PolicyExecuteResult:
        calls.append((request, context))
        return PolicyExecuteResult(invocation_id=context.invocation_id)

    with patch("vatuta.policy.agent.run_signature", side_effect=answers):
        result = asyncio.run(guided_check("Check example project", tmp_path, policy_config, ctx, None, execute))
    assert not result.errors and result.invocation_id == "guided-id"
    assert calls[0][1] is ctx and calls[0][0].controls[0].id == reference_control.id
    query_stage = next(stage for stage in ctx.stages if stage.name == "check_control_query")
    assert query_stage.output["controls"][0]["id"] == reference_control.id


def test_invalid_extraction_response_identifies_its_stage(
    reference_control: ControlDefinition, policy_config: PolicyConfig, tmp_path: Path
) -> None:
    """Malformed extracted values report extraction rather than selection failure."""
    save_controls([reference_control], tmp_path)
    pair = {"file": f"{reference_control.id}.yaml", "id": reference_control.id}
    answers = [Prediction(done=False, query={}), Prediction(done=True, selected_controls=[pair]), Prediction(values=[])]
    calls: list[Any] = []

    async def execute(request: Any, context: InvocationContext) -> PolicyExecuteResult:
        calls.append(request)
        return PolicyExecuteResult(invocation_id=context.invocation_id)

    with patch("vatuta.policy.agent.run_signature", side_effect=answers):
        result = asyncio.run(guided_check("check", tmp_path, policy_config, InvocationContext(), None, execute))
    assert result.errors[0].stage == "check_parameter_extraction"
    assert not calls


def test_guided_check_skips_extraction_without_parameters(
    reference_control: ControlDefinition, policy_config: PolicyConfig, tmp_path: Path
) -> None:
    """A control without declarations is dispatched without an extraction model call."""
    data = reference_control.model_dump(mode="json")
    data["parameters"] = {}
    for evidence in data["evidence"]:
        evidence["arguments"] = {}
    control = ControlDefinition.model_validate(data)
    save_controls([control], tmp_path)
    pair = {"file": f"{control.id}.yaml", "id": control.id}
    answers = [Prediction(done=False, query={}), Prediction(done=True, selected_controls=[pair])]
    calls: list[Any] = []

    async def execute(request: Any, context: InvocationContext) -> PolicyExecuteResult:
        calls.append(request)
        return PolicyExecuteResult(invocation_id=context.invocation_id)

    with patch("vatuta.policy.agent.run_signature", side_effect=answers) as model:
        result = asyncio.run(guided_check("check", tmp_path, policy_config, InvocationContext(), None, execute))
    assert not result.errors and len(calls) == 1
    assert calls[0].parameters == {} and model.call_count == 2


def test_guided_check_selects_one_same_id_variant(
    reference_control: ControlDefinition, policy_config: PolicyConfig, tmp_path: Path
) -> None:
    """The confirmed path identifies one variant even if another file has the same control ID."""
    save_controls([reference_control], tmp_path / "a")
    save_controls([reference_control], tmp_path / "b")
    pair = {"file": f"a/{reference_control.id}.yaml", "id": reference_control.id}
    answers = [
        Prediction(done=False, query={"files": [pair["file"]]}),
        Prediction(done=True, selected_controls=[pair]),
        Prediction(values={"repository": "example/project", "project": "EXAMPLE"}),
    ]
    calls: list[Any] = []

    async def execute(request: Any, context: InvocationContext) -> PolicyExecuteResult:
        calls.append(request)
        return PolicyExecuteResult(invocation_id=context.invocation_id)

    with patch("vatuta.policy.agent.run_signature", side_effect=answers):
        result = asyncio.run(guided_check("check", tmp_path, policy_config, InvocationContext(), None, execute))
    assert not result.errors and len(calls) == 1
    assert [control.id for control in calls[0].controls] == [reference_control.id]


def test_extraction_receives_only_confirmed_control_declarations(
    reference_control: ControlDefinition, policy_config: PolicyConfig, tmp_path: Path
) -> None:
    """Declarations of unselected controls never enter the parameter extraction request."""
    save_controls([reference_control], tmp_path)
    other = reference_control.model_dump(mode="json")
    other["id"] = "other-control"
    other["parameters"]["unselected_only"] = {"description": "other", "value_schema": {"type": "string"}}
    save_controls([ControlDefinition.model_validate(other)], tmp_path)
    pair = {"file": f"{reference_control.id}.yaml", "id": reference_control.id}
    answers = [
        Prediction(done=False, query={}),
        Prediction(done=True, selected_controls=[pair]),
        Prediction(values={"repository": "example/project", "project": "EXAMPLE"}),
    ]

    async def execute(request: Any, context: InvocationContext) -> PolicyExecuteResult:
        return PolicyExecuteResult(invocation_id=context.invocation_id)

    with patch("vatuta.policy.agent.run_signature", side_effect=answers) as model:
        result = asyncio.run(guided_check("check", tmp_path, policy_config, InvocationContext(), None, execute))
    assert not result.errors
    declarations = model.call_args_list[-1].kwargs["parameters"]
    assert {entry["name"] for entry in declarations} == set(reference_control.parameters)


def test_guided_check_rejects_confirmed_empty_selection(policy_config: PolicyConfig, tmp_path: Path) -> None:
    """An explicitly empty selection returns the documented error without dispatch."""
    calls: list[Any] = []

    async def execute(request: Any, context: InvocationContext) -> PolicyExecuteResult:
        calls.append(request)
        return PolicyExecuteResult(invocation_id=context.invocation_id)

    with patch("vatuta.policy.agent.run_signature", return_value=Prediction(done=True, selected_controls=[])):
        result = asyncio.run(guided_check("check", tmp_path, policy_config, InvocationContext(), None, execute))
    assert result.errors[0].code == "NO_CONTROLS_MATCHED"
    assert not calls


def test_guided_check_rejects_unseen_pair_without_execution(policy_config: PolicyConfig, tmp_path: Path) -> None:
    """A model cannot select a file and ID pair it has not seen."""
    calls: list[Any] = []

    async def execute(request: Any, context: InvocationContext) -> PolicyExecuteResult:
        calls.append(request)
        return PolicyExecuteResult(invocation_id=context.invocation_id)

    answer = Prediction(done=True, query={}, selected_controls=[{"file": "secret.yaml", "id": "secret"}])
    with patch("vatuta.policy.agent.run_signature", return_value=answer):
        result = asyncio.run(guided_check("check", tmp_path, policy_config, InvocationContext("id"), None, execute))
    assert result.errors[0].code == "INVALID_CONTROL_SELECTION"
    assert not calls


def test_guided_check_rejects_unconfirmed_selection(policy_config: PolicyConfig, tmp_path: Path) -> None:
    """Running out of query budget without explicit confirmation is an error."""
    policy_config.check_max_filter_queries = 1

    async def execute(request: Any, context: InvocationContext) -> PolicyExecuteResult:
        raise AssertionError("Execution must not be called")

    response = Prediction(done=False, query={}, selected_controls=[])
    with patch("vatuta.policy.agent.run_signature", return_value=response):
        result = asyncio.run(guided_check("check", tmp_path, policy_config, InvocationContext("id"), None, execute))
    assert result.errors[0].code == "CONTROL_SELECTION_INCOMPLETE"


def test_guided_check_cannot_confirm_truncated_candidate(
    reference_control: ControlDefinition, policy_config: PolicyConfig, tmp_path: Path
) -> None:
    """A pair omitted by the output-byte limit cannot be selected later."""
    save_controls([reference_control], tmp_path)
    policy_config.check_max_output_bytes = 10
    pair = {"file": f"{reference_control.id}.yaml", "id": reference_control.id}
    answers = [
        Prediction(done=False, query={}, selected_controls=[]),
        Prediction(done=True, query={}, selected_controls=[pair]),
    ]

    async def execute(request: Any, context: InvocationContext) -> PolicyExecuteResult:
        raise AssertionError("Execution must not be called")

    with patch("vatuta.policy.agent.run_signature", side_effect=answers) as runner:
        result = asyncio.run(guided_check("check", tmp_path, policy_config, InvocationContext("id"), None, execute))
    assert result.errors[0].code == "INVALID_CONTROL_SELECTION"
    import json

    observations = runner.call_args_list[1].kwargs["observations"]
    assert all(len(json.dumps(item).encode("utf-8")) <= policy_config.check_max_output_bytes for item in observations)


def test_guided_query_stays_within_client_scope(
    reference_control: ControlDefinition, policy_config: PolicyConfig, tmp_path: Path
) -> None:
    """A model query does not open invalid files outside the client's path scope."""
    save_controls([reference_control], tmp_path / "allowed")
    (tmp_path / "unrelated.yaml").write_text("invalid: [", encoding="utf-8")
    pair = {"file": f"allowed/{reference_control.id}.yaml", "id": reference_control.id}
    answers = [
        Prediction(done=False, query={}, selected_controls=[]),
        Prediction(done=True, query={}, selected_controls=[pair]),
        Prediction(values={"repository": "example/project", "project": "EXAMPLE"}),
    ]

    async def execute(request: Any, context: InvocationContext) -> PolicyExecuteResult:
        return PolicyExecuteResult(invocation_id=context.invocation_id)

    scope = ClientControlQuery(glob="allowed/**/*.yaml")
    with patch("vatuta.policy.agent.run_signature", side_effect=answers):
        result = asyncio.run(
            guided_check("check", tmp_path, policy_config, InvocationContext("id"), None, execute, scope=scope)
        )
    assert not result.errors


def test_guided_selection_rechecks_id_on_reload(
    reference_control: ControlDefinition, policy_config: PolicyConfig, tmp_path: Path
) -> None:
    """Changing a previously shown control ID prevents dispatch."""
    import yaml

    save_controls([reference_control], tmp_path)
    path = tmp_path / f"{reference_control.id}.yaml"
    pair = {"file": path.name, "id": reference_control.id}
    calls = 0

    def select(*args: Any, **kwargs: Any) -> Prediction:
        nonlocal calls
        calls += 1
        if calls == 1:
            return Prediction(done=False, query={}, selected_controls=[])
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        data["id"] = "changed-id"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return Prediction(done=True, query={}, selected_controls=[pair])

    async def execute(request: Any, context: InvocationContext) -> PolicyExecuteResult:
        raise AssertionError("Changed controls must not execute")

    with patch("vatuta.policy.agent.run_signature", side_effect=select):
        result = asyncio.run(guided_check("check", tmp_path, policy_config, InvocationContext("id"), None, execute))
    assert result.errors[0].code == "INVALID_CONTROL_SELECTION"


def test_guided_invalid_extracted_values_never_dispatch(
    reference_control: ControlDefinition, policy_config: PolicyConfig, tmp_path: Path
) -> None:
    """Invalid extracted parameters are rejected before invoking the execution callable."""
    save_controls([reference_control], tmp_path)
    pair = {"file": f"{reference_control.id}.yaml", "id": reference_control.id}
    answers = [
        Prediction(done=False, query={}, selected_controls=[]),
        Prediction(done=True, query={}, selected_controls=[pair]),
        Prediction(values={"repository": 42, "project": "EXAMPLE"}),
    ]

    async def execute(request: Any, context: InvocationContext) -> PolicyExecuteResult:
        raise AssertionError("Invalid parameters must not be dispatched")

    with patch("vatuta.policy.agent.run_signature", side_effect=answers):
        result = asyncio.run(guided_check("check", tmp_path, policy_config, InvocationContext("id"), None, execute))
    assert result.errors[0].code == "INVALID_PARAMETER_VALUE" and not result.results
