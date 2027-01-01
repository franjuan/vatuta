"""Contract tests for the policy Agent Skill."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from runpy import run_path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from vatuta.policy.files import save_controls
from vatuta.policy.models.control_definition import ControlDefinition


@pytest.mark.parametrize("command", ["query", "create", "execute", "sources", "doctor", "trace"])
def test_skill_script_has_pep723_and_delegates(command: str) -> None:
    """Each script declares Python compatibility, vatuta-only PEP 723 deps, and invokes the CLI."""
    import re

    path = Path("skills/vatuta-policy/scripts") / f"{command}.py"
    text = path.read_text(encoding="utf-8")
    assert "# /// script" in text and 'requires-python = ">=3.12,<3.14"' in text
    assert '"vatuta>=0.7.0,<1.0"' in text
    assert f'run("{command}")' in text
    deps_block = re.search(r"# dependencies = \[(.*?)\n# \]", text, re.DOTALL)
    assert deps_block is not None
    declared = re.findall(r'"([^"]+)"', deps_block.group(1))
    assert all(dep.startswith("vatuta") for dep in declared), declared


def test_skill_metadata_describes_policy_workflow() -> None:
    """The tracked skill exposes portable Agent Skills metadata without Poetry/repo assumptions."""
    content = Path("skills/vatuta-policy/SKILL.md").read_text(encoding="utf-8")
    metadata = yaml.safe_load(content.split("---", 2)[1])
    assert metadata["name"] == "vatuta-policy"
    assert metadata["description"]
    assert metadata["compatibility"]
    assert "poetry run" not in content
    assert "config/vatuta.yaml" in content  # documented only as legacy fallback alongside XDG
    assert "~/.config/vatuta/config.yaml" in content


@pytest.mark.parametrize("command", ["query", "create", "execute", "sources", "doctor", "trace"])
def test_skill_script_passes_arguments_to_shared_cli(command: str) -> None:
    """Arguments reach the same CLI handler without a second implementation."""
    script = Path("skills/vatuta-policy/scripts") / f"{command}.py"
    with patch("sys.argv", [str(script), "--format", "json"]), patch("vatuta.client.client.app") as app:
        run_path(str(script), run_name="__main__")
    app.assert_called_once_with(args=["policy", command, "--format", "json"])


@pytest.mark.parametrize("command", ["query", "create", "execute", "sources", "doctor", "trace"])
def test_skill_script_forwards_root_config_option_before_policy(command: str) -> None:
    """Root CLI options such as --config and --verbose are hoisted ahead of `policy`."""
    script = Path("skills/vatuta-policy/scripts") / f"{command}.py"
    argv = [str(script), "--config", "/tmp/custom.yaml", "--verbose", "--format", "json"]
    with patch("sys.argv", argv), patch("vatuta.client.client.app") as app:
        run_path(str(script), run_name="__main__")
    app.assert_called_once_with(
        args=["--config", "/tmp/custom.yaml", "--verbose", "policy", command, "--format", "json"]
    )


@pytest.mark.parametrize("matched", [True, False])
def test_query_script_matches_cli_json_and_exit_code(
    reference_control: ControlDefinition, tmp_path: Path, matched: bool
) -> None:
    """Script and CLI queries produce identical JSON and exit codes in isolated environments."""
    root = Path(__file__).resolve().parents[2]
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    shutil.copy(root / "tests/fixtures/policy/vatuta.yaml", config_dir / "vatuta.yaml")
    shutil.copy(root / "config/logging.yaml", config_dir / "logging.yaml")
    controls = tmp_path / "controls"
    if matched:
        save_controls([reference_control], controls)
    environment = {**os.environ, "PYTHONPATH": str(root), "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
    args = ["--controls-dir", str(controls), "--format", "json"]
    cli = subprocess.run(
        [sys.executable, "-m", "vatuta.client.client", "policy", "query", *args],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    script = subprocess.run(
        [sys.executable, str(root / "skills/vatuta-policy/scripts/query.py"), *args],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli.returncode == script.returncode == (0 if matched else 2)
    assert json.loads(cli.stdout) == json.loads(script.stdout)
    assert "Policy invocation:" in cli.stderr and "Policy invocation:" in script.stderr


@pytest.mark.parametrize(
    "command,arguments,expected",
    [
        ("create", ["--policy-file", "missing.md", "--format", "json"], 2),
        ("execute", ["--parameters", "not-json", "--format", "json"], 2),
    ],
)
def test_mutating_skill_scripts_match_cli_input_errors(
    tmp_path: Path, command: str, arguments: list[str], expected: int
) -> None:
    """Create and execute scripts share the CLI's input-error payload and exit status."""
    root = Path(__file__).resolve().parents[2]
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    shutil.copy(root / "tests/fixtures/policy/vatuta.yaml", config_dir / "vatuta.yaml")
    shutil.copy(root / "config/logging.yaml", config_dir / "logging.yaml")
    environment = {**os.environ, "PYTHONPATH": str(root), "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
    cli = subprocess.run(
        [sys.executable, "-m", "vatuta.client.client", "policy", command, *arguments],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    script = subprocess.run(
        [sys.executable, str(root / f"skills/vatuta-policy/scripts/{command}.py"), *arguments],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli.returncode == script.returncode == expected
    cli_data, script_data = json.loads(cli.stdout), json.loads(script.stdout)
    assert cli_data.pop("invocation_id") != script_data.pop("invocation_id")
    assert cli_data == script_data


def test_creation_script_matches_cli_trace_failure_without_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A trace failure has identical CLI and script payloads and leaves the output directory empty."""
    from typer.testing import CliRunner

    from vatuta.client.client import app
    from vatuta.models.config import ConfigLoader
    from vatuta.policy.models.error_detail import ErrorDetail
    from vatuta.policy.models.policy_create_result import PolicyCreateResult

    async def fail(request: Any, context: Any) -> PolicyCreateResult:
        return PolicyCreateResult(
            invocation_id=context.invocation_id,
            errors=[ErrorDetail(code="TRACE_WRITE_FAILED", stage="trace", message="Cannot save trace.")],
        )

    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    script = Path("skills/vatuta-policy/scripts/create.py")
    arguments = ["--policy-text", "A rule.", "--output-dir", str(tmp_path), "--format", "json"]
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy.PolicyService") as service,
    ):
        service.return_value.create.side_effect = fail
        cli = CliRunner().invoke(app, ["policy", "create", *arguments])
        with patch("sys.argv", [str(script), *arguments]), pytest.raises(SystemExit) as script_exit:
            run_path(str(script), run_name="__main__")
    script_output = capsys.readouterr().out
    assert cli.exit_code == script_exit.value.code == 1
    cli_data, script_data = json.loads(cli.stdout), json.loads(script_output)
    assert cli_data.pop("invocation_id") != script_data.pop("invocation_id")
    assert cli_data == script_data and not list(tmp_path.glob("*.yaml"))


def test_execute_script_matches_cli_with_explicit_parameters(
    reference_control: ControlDefinition, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both entry points forward the same selected controls and explicit parameter values."""
    from typer.testing import CliRunner

    from vatuta.client.client import app
    from vatuta.models.config import ConfigLoader
    from vatuta.policy.models.policy_execute_result import PolicyExecuteResult

    save_controls([reference_control], tmp_path)
    calls: list[Any] = []

    async def execute(request: Any, context: Any) -> PolicyExecuteResult:
        calls.append(request)
        return PolicyExecuteResult(invocation_id=context.invocation_id)

    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    script = Path("skills/vatuta-policy/scripts/execute.py")
    arguments = ["--controls-dir", str(tmp_path), "--parameters", '{"repository":"repo","project":"P"}']
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy.PolicyService") as service,
    ):
        service.return_value.execute.side_effect = execute
        cli = CliRunner().invoke(app, ["policy", "execute", *arguments])
        with patch("sys.argv", [str(script), *arguments]), pytest.raises(SystemExit) as script_exit:
            run_path(str(script), run_name="__main__")
    script_output = capsys.readouterr().out
    assert cli.exit_code == script_exit.value.code == 0
    cli_data, script_data = json.loads(cli.stdout), json.loads(script_output)
    assert cli_data.pop("invocation_id") != script_data.pop("invocation_id")
    assert cli_data == script_data and calls[0].parameters == calls[1].parameters


def test_creation_script_matches_cli_partial_persistence(
    reference_control: ControlDefinition, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both entry points keep completed files and report the same unwritten paths."""
    from typer.testing import CliRunner

    from vatuta.client.client import app
    from vatuta.models.config import ConfigLoader
    from vatuta.policy.files import _write_one
    from vatuta.policy.models.policy_create_result import PolicyCreateResult

    second = reference_control.model_copy(update={"id": "second-control"})

    async def create(request: Any, context: Any) -> PolicyCreateResult:
        return PolicyCreateResult(invocation_id=context.invocation_id, controls=[reference_control, second])

    def write(path: Path, text: str) -> None:
        if path.name == "second-control.yaml":
            raise OSError("disk full")
        _write_one(path, text)

    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    script = Path("skills/vatuta-policy/scripts/create.py")
    cli_args = ["--policy-text", "A rule.", "--output-dir", str(tmp_path / "cli")]
    script_args = ["--policy-text", "A rule.", "--output-dir", str(tmp_path / "script")]
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy.PolicyService") as service,
        patch("vatuta.policy.files._write_one", side_effect=write),
    ):
        service.return_value.create.side_effect = create
        cli = CliRunner().invoke(app, ["policy", "create", *cli_args])
        with patch("sys.argv", [str(script), *script_args]), pytest.raises(SystemExit) as script_exit:
            run_path(str(script), run_name="__main__")
    script_output = capsys.readouterr().out
    assert cli.exit_code == script_exit.value.code == 1
    cli_data, script_data = json.loads(cli.stdout), json.loads(script_output)
    assert cli_data.pop("invocation_id") != script_data.pop("invocation_id")
    assert cli_data == script_data
    assert cli_data["errors"][0]["unsaved_paths"] == ["second-control.yaml"]
    assert (tmp_path / "cli" / f"{reference_control.id}.yaml").exists()
    assert (tmp_path / "script" / f"{reference_control.id}.yaml").exists()


def test_vatuta_skill_list_and_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`vatuta skill list` and `install` discover and install bundled skills across targets."""
    from typer.testing import CliRunner

    from vatuta.client.client import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    runner = CliRunner()

    with patch("vatuta.client.client.setup_logging"):
        listed = runner.invoke(app, ["skill", "list", "--format", "json"])
        assert listed.exit_code == 0, listed.output
        skills_data = json.loads(listed.stdout)["skills"]
        assert [item["name"] for item in skills_data] == ["vatuta-policy"]

        default_install = runner.invoke(app, ["skill", "install", "--format", "json"])
        assert default_install.exit_code == 0, default_install.output
        dest = tmp_path / "home" / ".agents" / "skills" / "vatuta-policy"
        assert (dest / "SKILL.md").is_file()
        for name in ("query", "create", "execute", "sources", "doctor", "trace"):
            assert (dest / "scripts" / f"{name}.py").is_file()

        no_force = runner.invoke(app, ["skill", "install"])
        assert no_force.exit_code == 1

        forced = runner.invoke(app, ["skill", "install", "--force"])
        assert forced.exit_code == 0

        project_claude = runner.invoke(app, ["skill", "install", "--project", "--target", "claude"])
        assert project_claude.exit_code == 0
        assert (tmp_path / ".claude" / "skills" / "vatuta-policy" / "SKILL.md").is_file()

        explicit_dir = runner.invoke(app, ["skill", "install", "--dir", str(tmp_path / "custom")])
        assert explicit_dir.exit_code == 0
        assert (tmp_path / "custom" / "vatuta-policy" / "SKILL.md").is_file()

        missing = runner.invoke(app, ["skill", "install", "nonexistent"])
        assert missing.exit_code == 2
