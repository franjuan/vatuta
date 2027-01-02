"""Evaluator boundary tests."""

from typing import Any
from unittest.mock import patch

import jsonata
import pytest

from vatuta.policy.expression_error import ExpressionError
from vatuta.policy.expressions import (
    compile_cel,
    compile_jsonata,
    evaluate_cel,
    evaluate_completeness,
    extract_argument_template_params,
    render_argument_template,
    render_violation_message,
    run_discovery_query,
    run_selection,
    truncate_output,
)
from vatuta.policy.subjects import has_valid_identity, validate_subjects


def test_jsonata_compilation_applies_runtime_and_depth_limits() -> None:
    """Every JSONata expression uses the approved bounded evaluator and regex engine."""
    with patch("vatuta.policy.expressions.jsonata.Jsonata", wraps=jsonata.Jsonata) as constructor:
        compile_jsonata("1")
    args = constructor.call_args.args
    assert callable(args[1])
    assert args[2:] == (60_000, 200)


def test_selection_empty_vs_null_vs_object() -> None:
    """Missing and [] are empty; null and scalars are errors; one object is normalized."""
    assert run_selection("nothing", {}, {}) == []
    assert run_selection("[]", {}, {}) == []
    assert run_selection("evidence.one", {"one": {"id": "1"}}, {}) == [{"id": "1"}]
    for bad in ("null", "5"):
        with pytest.raises(ExpressionError):
            run_selection(bad, {}, {})


def test_selection_uses_parameters() -> None:
    """Selection sees the control's resolved parameters."""
    assert run_selection("parameters.x", {}, {"x": [{"id": "a"}]}) == [{"id": "a"}]


@pytest.mark.parametrize("expr", ["$now()", "($f := $millis; $f())", "$random()", "$shuffle([1])", "$eval('1')"])
def test_nondeterministic_builtins_rejected(expr: str) -> None:
    """Disabled builtins fail including aliases."""
    with pytest.raises(ExpressionError):
        compile_jsonata(expr)


def test_syntax_error_wrapped() -> None:
    """Syntax errors become ExpressionError."""
    with pytest.raises(ExpressionError):
        compile_jsonata("(")


def test_truncation_marker_within_budget() -> None:
    """Long output is cut inside the byte budget with the marker."""
    out = truncate_output("é" * 500, 100)
    assert out.endswith("[TRUNCATED]") and len(out.encode()) <= 100
    assert truncate_output("short", 100) == "short"


def test_discovery_query_observations() -> None:
    """Errors and missing results are observations."""
    ctx: dict[str, Any] = {"evidence": {"a": [1, 2]}, "parameters": {}}
    assert run_discovery_query("evidence.a", ctx, 100) == "[1, 2]".replace(" ", "")[:0] + "[1, 2]"
    assert run_discovery_query("evidence.zzz", ctx, 100) == "missing"
    assert run_discovery_query("(", ctx, 100).startswith("ERROR")
    assert len(run_discovery_query("evidence.a", ctx, 5).encode()) <= 5
    assert len(run_discovery_query("missing", ctx, 2).encode()) <= 2


def test_cel_strict_boolean() -> None:
    """Only booleans are accepted; null checks work."""
    program = compile_cel('subject.s != null && subject.s == "Approved"')
    assert evaluate_cel(program, {"s": "Approved"}, {}) is True
    assert evaluate_cel(program, {"s": None}, {}) is False
    with pytest.raises(ExpressionError):
        evaluate_cel(compile_cel("subject.n"), {"n": 1}, {})
    with pytest.raises(ExpressionError):
        evaluate_cel(compile_cel("subject.missing == 1"), {"n": 1}, {})
    with pytest.raises(ExpressionError):
        compile_cel("1 +")


def test_completeness_strict() -> None:
    """Only a strict boolean is accepted."""
    assert evaluate_completeness("data.complete = true", {"complete": True}, {}, {}) is True
    assert evaluate_completeness("data.complete = true", {"complete": False}, {}, {}) is False
    assert evaluate_completeness("data.x", {"x": 1}, {}, {}) is None
    assert evaluate_completeness("nothing", {}, {}, {}) is None


def test_argument_template_rendering() -> None:
    """Argument templates extract unique identifiers and render scalar values safely."""
    tpl = "repo:{owner}/{repo} open:{flag} limit:{limit} {{lit}}"
    assert extract_argument_template_params(tpl) == ("owner", "repo", "flag", "limit")
    assert render_argument_template(tpl, {"owner": "acme", "repo": "api", "flag": True, "limit": 50}) == (
        "repo:acme/api open:true limit:50 {lit}"
    )
    with pytest.raises(ExpressionError):
        render_argument_template("repo:{owner}", {"owner": ["acme"]})
    with pytest.raises(ExpressionError):
        render_argument_template("repo:{owner}", {})


def test_render_message() -> None:
    """Direct, nested, subject-prefixed and parameter fields render; null prints as null."""
    subject = {"descriptive_id": "PR1", "ticket_status": None, "n": {"k": "v"}}
    text = render_violation_message(
        "{descriptive_id} {ticket_status} {n.k} {subject.descriptive_id} {parameters.repo} {{x}}",
        subject,
        {"repo": "r"},
    )
    assert text == "PR1 null v PR1 r {x}"


@pytest.mark.parametrize(
    "template", ["{x.__class__}", "{a[0]}", "{missing}", "{x!r}", "{x:>5}", "{", "   ", "{parameters.zz}", "{x()}"]
)
def test_render_rejects_unsafe_or_invalid(template: str) -> None:
    """Missing fields, unsafe syntax and blank output fail."""
    with pytest.raises(ExpressionError):
        render_violation_message(template, {"x": 1, "a": [1]}, {})


def test_selection_reports_invalid_and_duplicate_subject_indices() -> None:
    """Invalid entries and repeated IDs are isolated while valid subjects remain available."""
    subjects = [
        {"id": "a", "descriptive_id": "A"},
        {"id": " ", "descriptive_id": "invalid"},
        {"id": "a", "descriptive_id": "duplicate"},
        {"id": "b", "descriptive_id": "B"},
    ]
    valid, errors = validate_subjects(subjects)
    assert [subject["id"] for subject in valid] == ["a", "b"]
    assert [(error.code, error.selection_index, error.subject_id) for error in errors] == [
        ("INVALID_SUBJECT", 1, None),
        ("DUPLICATE_SUBJECT_ID", 2, "a"),
    ]


def test_subject_identity() -> None:
    """Whitespace-only or non-string ids are invalid."""
    assert has_valid_identity({"id": "1", "descriptive_id": "d"})
    assert not has_valid_identity({"id": " ", "descriptive_id": "d"})
    assert not has_valid_identity({"id": 1, "descriptive_id": "d"})
    assert not has_valid_identity("x")
