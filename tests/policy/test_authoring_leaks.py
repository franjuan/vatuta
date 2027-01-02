"""Tests for full-pipeline `construction_value` leak detection across authoring stages and demo controls."""

from pathlib import Path
from types import SimpleNamespace

import yaml

from evals.policy.metrics import score_criterion, score_rule_evidence_bindings, score_selection
from vatuta.policy.authoring_verifier import (
    find_hardcoded_binding_literals,
    find_hardcoded_construction_values,
    find_hardcoded_criterion_values,
    find_hardcoded_expression_literals,
    verify_criterion_attempt,
    verify_selection_attempt,
)
from vatuta.policy.models.evidence_declaration import EvidenceDeclaration
from vatuta.policy.models.evidence_draft import EvidenceDraft
from vatuta.policy.models.parameter_declaration import ParameterDeclaration

_PARAMS = {
    "github_owner": ParameterDeclaration(
        description="Owner",
        required=True,
        value_schema={"type": "string", "pattern": "^[a-z-]+$"},
        construction_value="franjuan",
    ),
    "jira_project": ParameterDeclaration(
        description="Project",
        required=True,
        value_schema={"type": "string", "pattern": "^[A-Z]+$"},
        construction_value="PAY",
    ),
}


def test_detects_leaks_in_binding_literals() -> None:
    """Literal argument bindings cannot embed a non-fixed parameter's `construction_value`."""
    draft = EvidenceDraft.model_validate(
        {
            "name": "issues",
            "server": "jira",
            "tool": "jira_search",
            "arguments": {"jql": {"literal": "project = PAY"}},
        }
    )
    leaks = find_hardcoded_binding_literals([draft], _PARAMS)
    assert leaks == [("issues", "jql", "jira_project", "PAY")]


def test_detects_unbound_parameter_leak_in_complete_when() -> None:
    """`complete_when` checks ALL non-fixed parameters even when not referenced by `arguments`."""
    decl = EvidenceDeclaration.model_validate(
        {
            "name": "issues",
            "server": "jira",
            "tool": "jira_search",
            "arguments": {"jql": {"literal": "issuetype = Bug"}},
            "complete_when": 'arguments.jql = "project = PAY"',
        }
    )
    leaks = find_hardcoded_construction_values([decl], _PARAMS)
    assert leaks == [("issues", "jira_project", "PAY")]


def test_detects_leaks_in_selection_and_criterion() -> None:
    """Selection and criterion verifiers reject hardcoded `construction_value` tokens."""
    assert find_hardcoded_expression_literals('evidence.x[owner = "franjuan"]', _PARAMS) == [
        ("github_owner", "franjuan")
    ]
    assert find_hardcoded_criterion_values(
        {"mode": "deterministic", "expression": 'subject.project == "PAY"', "violation_message": "Fix PAY ticket."},
        _PARAMS,
    ) == [("expression", "jira_project", "PAY"), ("violation_message", "jira_project", "PAY")]

    _, code, _ = verify_selection_attempt('evidence.x[owner = "franjuan"]', [], _PARAMS)
    assert code == "INVALID_CONTROL"

    _, crit_code, _ = verify_criterion_attempt(
        {"id": "c1", "description": "d", "tags": [], "source": {"policy": "p", "rule": "r", "excerpt": "e"}},
        [],
        "evidence.x",
        {
            "mode": "llm",
            "condition": "Must belong to PAY",
            "deterministic_insufficiency": "s",
            "subject_paths": ["/a"],
            "violation_message": "Bad",
        },
        {},
        {k: v.model_dump(mode="json") for k, v in _PARAMS.items()},
        None,
        {},
        lambda: None,
    )
    assert crit_code == "INVALID_CONTROL"


def test_metrics_cap_score_on_leaks() -> None:
    """Evaluation metrics cap scores at 0.40 when `construction_value` leaks occur."""
    raw_params = {k: v.model_dump(mode="json") for k, v in _PARAMS.items()}
    bind_gold = SimpleNamespace(
        tools={"jira": ["jira_search"]},
        catalog=raw_params,
        selected_tools=[{"server": "jira", "tool": "jira_search"}],
        live_schemas={},
        expected_tools=["jira.jira_search"],
    )
    bind_pred = SimpleNamespace(
        new_parameters={},
        evidence=[
            {
                "name": "issues",
                "server": "jira",
                "tool": "jira_search",
                "arguments": {"jql": {"literal": "project = PAY"}},
            }
        ],
    )
    assert score_rule_evidence_bindings(bind_gold, bind_pred).score <= 0.40

    sel_gold = SimpleNamespace(parameters=raw_params, gold_selection_cases=[])
    sel_pred = SimpleNamespace(selection='evidence.x[project = "PAY"]', selection_tests=[{"description": "t"}])
    assert score_selection(sel_gold, sel_pred).score <= 0.40

    crit_gold = SimpleNamespace(parameters=raw_params, gold_subjects=[])
    crit_pred = SimpleNamespace(
        criterion={"mode": "deterministic", "expression": 'subject.p == "PAY"', "violation_message": "bad"},
        criterion_tests=[
            {
                "description": "t",
                "subject": {"id": "1", "descriptive_id": "1", "p": "PAY"},
                "expected_state": "COMPLIANT",
            }
        ],
    )
    assert score_criterion(crit_gold, crit_pred).score <= 0.40


def test_active_demo_controls_are_leak_free() -> None:
    """All active controls in `pocs/policy_demo/controls/` pass full-pipeline leak checks."""
    controls_dir = Path("pocs/policy_demo/controls")
    assert not Path("pocs/policy_demo/controls_by_rule").exists()
    files = sorted(controls_dir.glob("*.yaml"))
    assert len(files) == 4
    for path in files:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        params = raw.get("parameters", {})
        decls = [EvidenceDeclaration.model_validate(item) for item in raw.get("evidence", [])]
        drafts = [
            EvidenceDraft.model_validate({k: item[k] for k in ("name", "server", "tool", "arguments")})
            for item in raw.get("evidence", [])
        ]
        assert find_hardcoded_binding_literals(drafts, params) == [], path.name
        assert find_hardcoded_construction_values(decls, params) == [], path.name
        assert find_hardcoded_expression_literals(raw.get("selection", ""), params) == [], path.name
        assert find_hardcoded_criterion_values(raw.get("criterion", {}), params) == [], path.name
