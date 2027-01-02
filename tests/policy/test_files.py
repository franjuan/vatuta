"""Local control-file persistence tests."""

from pathlib import Path
from unittest.mock import patch

import pytest

from vatuta.policy.files import query_controls, save_controls
from vatuta.policy.models.client_control_query import ClientControlQuery
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.policy_error import PolicyError


def test_save_writes_complete_valid_control(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """Saved YAML round-trips as the same complete control."""
    import yaml

    paths = save_controls([reference_control], tmp_path / "nested")
    assert paths == [Path(f"{reference_control.id}.yaml")]
    saved = ControlDefinition.model_validate(
        yaml.safe_load((tmp_path / "nested" / paths[0]).read_text(encoding="utf-8"))
    )
    assert saved == reference_control


def test_save_controls_prechecks_all_paths(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """An existing destination prevents the entire batch from being written."""
    second = reference_control.model_copy(update={"id": "second-control"})
    existing = tmp_path / "second-control.yaml"
    existing.write_text("untouched", encoding="utf-8")
    with pytest.raises(PolicyError) as exc:
        save_controls([reference_control, second], tmp_path)
    assert exc.value.errors[0].code == "CONTROL_FILE_EXISTS"
    assert existing.read_text(encoding="utf-8") == "untouched"
    assert not (tmp_path / f"{reference_control.id}.yaml").exists()


def test_partial_write_failure_lists_unsaved_paths(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """Successful earlier files remain and all unwritten paths are reported."""
    from vatuta.policy.files import _write_one

    second = reference_control.model_copy(update={"id": "second-control"})
    third = reference_control.model_copy(update={"id": "third-control"})

    def write(path: Path, text: str) -> None:
        if path.name == "second-control.yaml":
            raise OSError("disk full")
        _write_one(path, text)

    with patch("vatuta.policy.files._write_one", side_effect=write):
        with pytest.raises(PolicyError) as exc:
            save_controls([reference_control, second, third], tmp_path)
    assert (tmp_path / f"{reference_control.id}.yaml").exists()
    assert exc.value.errors[0].code == "CONTROL_FILE_WRITE_FAILED"
    assert exc.value.errors[0].unsaved_paths == ["second-control.yaml", "third-control.yaml"]


def test_scoped_query_avoids_unrelated_invalid_yaml(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """File scoping happens before loading unrelated invalid YAML."""
    save_controls([reference_control], tmp_path / "team")
    (tmp_path / "bad.yaml").write_text("invalid: [", encoding="utf-8")
    result = query_controls(tmp_path, ClientControlQuery(glob="team/**/*.yaml"))
    assert not result.errors
    assert result.controls[0]["file"] == f"team/{reference_control.id}.yaml"
    assert query_controls(tmp_path, ClientControlQuery()).errors[0].code == "INVALID_CONTROL_FILE"


def test_query_metadata_filter_and_duplicate_selected_ids(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """Duplicate IDs fail only when both matching files are selected."""
    save_controls([reference_control], tmp_path / "one")
    save_controls([reference_control], tmp_path / "two")
    query = ClientControlQuery(files=[f"one/{reference_control.id}.yaml"], ids=["reference-*"])
    assert len(query_controls(tmp_path, query).controls) == 1
    assert query_controls(tmp_path, ClientControlQuery(ids=["reference-*"])).errors[0].code == "DUPLICATE_CONTROL_ID"


def test_query_refuses_path_escape(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """Explicit file selectors cannot leave the controls root."""
    root = tmp_path / "controls"
    root.mkdir()
    save_controls([reference_control], tmp_path)
    query = ClientControlQuery(files=[f"../{reference_control.id}.yaml"])
    assert query_controls(root, query).errors[0].code == "INVALID_CONTROL_FILE"


@pytest.mark.parametrize(
    "content",
    [
        "id: first\nid: second\n",
        "---\na: 1\n---\nb: 2\n",
        "value: &recursive [*recursive]\n",
        "value: !!python/object/apply:os.system ['false']\n",
    ],
)
def test_query_rejects_unsafe_or_ambiguous_yaml(tmp_path: Path, content: str) -> None:
    """Duplicate keys, multiple documents, recursive aliases, and unsafe tags are rejected."""
    (tmp_path / "invalid.yaml").write_text(content, encoding="utf-8")
    assert query_controls(tmp_path, ClientControlQuery()).errors[0].code == "INVALID_CONTROL_FILE"


def test_query_rejects_duplicate_keys_in_valid_control(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """Duplicate keys are rejected even when the resulting control would otherwise validate."""
    path = tmp_path / f"{reference_control.id}.yaml"
    save_controls([reference_control], tmp_path)
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\ndescription: silently overwritten\n")
    assert query_controls(tmp_path, ClientControlQuery()).errors[0].code == "INVALID_CONTROL_FILE"


def test_query_rejects_selected_external_symlink_but_ignores_unselected_one(
    reference_control: ControlDefinition, tmp_path: Path
) -> None:
    """Scoped queries do not read symlink targets outside the control root."""
    root = tmp_path / "controls"
    save_controls([reference_control], root / "inside")
    outside = tmp_path / "outside.yaml"
    outside.write_text("outside", encoding="utf-8")
    (root / "escape.yaml").symlink_to(outside)
    selected = query_controls(root, ClientControlQuery(glob="inside/**/*.yaml"))
    assert not selected.errors and len(selected.controls) == 1
    assert query_controls(root, ClientControlQuery(files=["escape.yaml"])).errors[0].code == "INVALID_CONTROL_FILE"


def test_query_glob_distinguishes_single_and_recursive_wildcards(
    reference_control: ControlDefinition, tmp_path: Path
) -> None:
    """A single star does not cross directories, while double star includes nested files."""
    save_controls([reference_control], tmp_path / "team" / "nested" / "deeper")
    assert query_controls(tmp_path, ClientControlQuery(glob="team/*.yaml")).errors[0].code == "NO_CONTROLS_MATCHED"
    assert len(query_controls(tmp_path, ClientControlQuery(glob="team/**/*.yaml")).controls) == 1


def test_query_intersects_files_and_glob_and_can_omit_parameter_merge(
    reference_control: ControlDefinition, tmp_path: Path
) -> None:
    """File and glob scope are intersected before reads, with optional summary projection."""
    save_controls([reference_control], tmp_path / "team")
    bad = tmp_path / "invalid.yaml"
    bad.write_text("invalid: [", encoding="utf-8")
    query = ClientControlQuery(
        files=[f"team/{reference_control.id}.yaml", "invalid.yaml"],
        glob="team/**/*.yaml",
        projection=["id"],
        include_merged_parameters=False,
    )
    result = query_controls(tmp_path, query)
    assert not result.errors
    assert result.controls == [{"file": f"team/{reference_control.id}.yaml", "id": reference_control.id}]
    assert "merged_parameters" not in result.model_dump(mode="json")


def test_query_combines_metadata_filters(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """Distinct fields combine with AND, and lists match any listed value."""
    save_controls([reference_control], tmp_path)
    query = ClientControlQuery(
        policy_ids=["other", reference_control.source.policy],
        tags=["other", reference_control.tags[0]],
        evaluation_mode="deterministic",
        parameter_names=["repository"],
        evidence_tool="reference_prs",
        text_query="PULL REQUEST",
    )
    assert len(query_controls(tmp_path, query).controls) == 1
    query.evidence_server = "missing"
    assert query_controls(tmp_path, query).errors[0].code == "NO_CONTROLS_MATCHED"
