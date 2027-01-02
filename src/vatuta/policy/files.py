"""Safe client-side persistence of validated control files."""

import os
import tempfile
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from vatuta.policy.evidence_error import EvidenceError
from vatuta.policy.evidence_response import normalize_json
from vatuta.policy.models.client_control_query import ClientControlQuery
from vatuta.policy.models.client_control_query_result import ClientControlQueryResult
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.parameters import merge_parameters
from vatuta.policy.policy_error import PolicyError
from vatuta.policy.strict_yaml_loader import StrictYAMLLoader


def _write_one(path: Path, text: str) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=".vatuta-policy-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def save_controls(controls: list[ControlDefinition], directory: Path) -> list[Path]:
    """Save controls without overwriting and report any unwritten paths on failure."""
    names = [f"{control.id}.yaml" for control in controls]
    if len(set(names)) != len(names) or any((directory / name).exists() for name in names):
        raise PolicyError(
            [
                ErrorDetail(
                    code="CONTROL_FILE_EXISTS", stage="client_persistence", message="A control file already exists."
                )
            ]
        )
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PolicyError(
            [
                ErrorDetail(
                    code="CONTROL_FILE_WRITE_FAILED",
                    stage="client_persistence",
                    message="Cannot create output directory.",
                    unsaved_paths=names,
                )
            ],
            1,
        ) from exc
    written: list[Path] = []
    for index, (control, name) in enumerate(zip(controls, names, strict=True)):
        path = directory / name
        try:
            _write_one(path, yaml.safe_dump(control.model_dump(mode="json"), sort_keys=False, allow_unicode=True))
        except OSError as exc:
            raise PolicyError(
                [
                    ErrorDetail(
                        code="CONTROL_FILE_WRITE_FAILED",
                        stage="client_persistence",
                        message="Cannot save control file.",
                        unsaved_paths=names[index:],
                    )
                ],
                1,
            ) from exc
        written.append(Path(name))
    return written


def _query_error(code: str, message: str) -> PolicyError:
    return PolicyError([ErrorDetail(code=code, stage="query", message=message)])


def _within(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise _query_error("INVALID_CONTROL_FILE", "Control file is outside the controls directory.")
    return resolved


def _glob_matches(relative: str, pattern: str) -> bool:
    if "/" not in pattern:
        return fnmatchcase(Path(relative).name, pattern)
    return _match_parts(relative.split("/"), pattern.split("/"))


def _match_parts(parts: list[str], patterns: list[str]) -> bool:
    if not patterns:
        return not parts
    if patterns[0] == "**":
        return _match_parts(parts, patterns[1:]) or bool(parts and _match_parts(parts[1:], patterns))
    return bool(parts and fnmatchcase(parts[0], patterns[0]) and _match_parts(parts[1:], patterns[1:]))


def _query_paths(directory: Path, query: ClientControlQuery) -> list[tuple[Path, str]]:
    root = directory.resolve()
    paths = [root / name for name in query.files] if query.files is not None else sorted(root.rglob("*.yaml"))
    selected: list[tuple[Path, str]] = []
    for path in paths:
        try:
            lexical = path.relative_to(root).as_posix()
        except ValueError:
            raise _query_error("INVALID_CONTROL_FILE", "Control file is outside the controls directory.") from None
        if query.glob is not None and not _glob_matches(lexical, query.glob):
            continue
        resolved = _within(root, path)
        relative = resolved.relative_to(root).as_posix()
        if not relative.endswith(".yaml") or not resolved.is_file():
            raise _query_error("INVALID_CONTROL_FILE", "Selected control file is not a YAML file.")
        selected.append((resolved, relative))
    return selected


def _load_control(path: Path) -> ControlDefinition:
    try:
        loader = StrictYAMLLoader(path.read_text(encoding="utf-8"))
        try:
            data = normalize_json(loader.get_single_data())
        finally:
            loader.dispose()
        return ControlDefinition.model_validate(data)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError, EvidenceError, ValueError) as exc:
        raise _query_error("INVALID_CONTROL_FILE", "Control file cannot be read or validated.") from exc


def _matches(control: ControlDefinition, query: ClientControlQuery) -> bool:
    checks = [
        query.ids is None or any(fnmatchcase(control.id, pattern) for pattern in query.ids),
        query.policy_ids is None or control.source.policy in query.policy_ids,
        query.rule_ids is None or control.source.rule in query.rule_ids,
        query.tags is None or bool(set(query.tags) & set(control.tags)),
        query.evaluation_mode is None or control.criterion.mode == query.evaluation_mode,
        query.evidence_server is None or any(item.server == query.evidence_server for item in control.evidence),
        query.evidence_tool is None or any(item.tool == query.evidence_tool for item in control.evidence),
        query.parameter_names is None or bool(set(query.parameter_names) & set(control.parameters)),
        query.text_query is None
        or query.text_query.casefold() in (control.description + " " + control.source.excerpt).casefold(),
    ]
    return all(checks)


def _project(control: ControlDefinition, relative: str, projection: list[str]) -> dict[str, Any]:
    data = control.model_dump(mode="json")
    if projection != ["full"]:
        if any(field not in data for field in projection):
            raise _query_error("INVALID_REQUEST", "Unknown control projection field.")
        data = {key: data[key] for key in projection}
    return {"file": relative, **data}


def query_controls(directory: Path, query: ClientControlQuery) -> ClientControlQueryResult:
    """Find controls within a scoped directory and optionally merge their parameters."""
    try:
        matches = [
            (control, relative)
            for path, relative in _query_paths(directory, query)
            if _matches(control := _load_control(path), query)
        ]
        if not matches:
            raise _query_error("NO_CONTROLS_MATCHED", "No controls matched the query.")
        controls = [control for control, _ in matches]
        if len({control.id for control in controls}) != len(controls):
            raise _query_error("DUPLICATE_CONTROL_ID", "Multiple selected controls have the same ID.")
        merged, errors = merge_parameters(controls) if query.include_merged_parameters else (None, [])
        if errors:
            return ClientControlQueryResult(errors=errors)
        return ClientControlQueryResult(
            controls=[_project(control, path, query.projection) for control, path in matches], merged_parameters=merged
        )
    except PolicyError as exc:
        return ClientControlQueryResult(errors=exc.errors)
