"""Unit tests for PEP 723 script dependency auditing."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "audit_pep723.py"


def _load_audit_module() -> ModuleType:
    """Load ``scripts/audit_pep723.py`` as a module for testing."""
    spec = importlib.util.spec_from_file_location("audit_pep723", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit_pep723 = _load_audit_module()


def test_extract_pep723_dependencies_present(tmp_path: Path) -> None:
    """Extract dependencies when a valid PEP 723 script block is present."""
    script = tmp_path / "example.py"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "# /// script\n"
        '# requires-python = ">=3.12"\n'
        "# dependencies = [\n"
        '#     "vatuta>=0.7.0,<1.0",\n'
        '#     "httpx>=0.27",\n'
        "# ]\n"
        "# ///\n"
        'print("ok")\n',
        encoding="utf-8",
    )
    assert audit_pep723.extract_pep723_dependencies(script) == [
        "vatuta>=0.7.0,<1.0",
        "httpx>=0.27",
    ]


def test_extract_pep723_dependencies_absent(tmp_path: Path) -> None:
    """Return None for regular Python files without a PEP 723 block."""
    script = tmp_path / "regular.py"
    script.write_text('assert "# /// script" in "x"\n', encoding="utf-8")
    assert audit_pep723.extract_pep723_dependencies(script) is None


def test_extract_pep723_dependencies_multiple_blocks_raises(tmp_path: Path) -> None:
    """Raise ValueError when a script contains multiple PEP 723 script blocks."""
    script = tmp_path / "dup.py"
    script.write_text(
        "# /// script\n# dependencies = []\n# ///\n" "# /// script\n# dependencies = []\n# ///\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Multiple PEP 723 script blocks"):
        audit_pep723.extract_pep723_dependencies(script)


def test_collect_external_dependencies_filters_vatuta(tmp_path: Path) -> None:
    """Exclude local vatuta requirements while keeping external dependencies."""
    s1 = tmp_path / "a.py"
    s1.write_text(
        '# /// script\n# dependencies = ["vatuta>=0.7.0,<1.0", "rich>=13.0"]\n# ///\n',
        encoding="utf-8",
    )
    s2 = tmp_path / "b.py"
    s2.write_text(
        '# /// script\n# dependencies = ["vatuta[rag]>=0.7.0", "rich>=13.0", "vatuta-helper>=1.0"]\n# ///\n',
        encoding="utf-8",
    )
    assert audit_pep723.collect_external_dependencies([s1, s2]) == [
        "rich>=13.0",
        "vatuta-helper>=1.0",
    ]


def test_find_pep723_scripts_skips_excluded_dirs(tmp_path: Path) -> None:
    """Find PEP 723 scripts while skipping excluded directories."""
    kept = tmp_path / "skills" / "demo" / "run.py"
    kept.parent.mkdir(parents=True)
    kept.write_text('# /// script\n# dependencies = ["vatuta>=0.7.0"]\n# ///\n', encoding="utf-8")

    ignored = tmp_path / "tests" / "fixture.py"
    ignored.parent.mkdir(parents=True)
    ignored.write_text('# /// script\n# dependencies = ["httpx"]\n# ///\n', encoding="utf-8")

    assert audit_pep723.find_pep723_scripts(tmp_path) == [kept]


def test_load_ignore_flags(tmp_path: Path) -> None:
    """Parse non-comment vulnerability IDs into --ignore-vuln flags."""
    ignore_file = tmp_path / ".pip-audit-ignore"
    ignore_file.write_text("# comment\n\nCVE-2025-69872\nPYSEC-2026-4403\n", encoding="utf-8")
    assert audit_pep723.load_ignore_flags(ignore_file) == [
        "--ignore-vuln",
        "CVE-2025-69872",
        "--ignore-vuln",
        "PYSEC-2026-4403",
    ]


def test_main_no_external_deps_skips_pip_audit(tmp_path: Path) -> None:
    """Exit 0 without invoking pip-audit when only vatuta is declared."""
    script = tmp_path / "only_vatuta.py"
    script.write_text(
        '# /// script\n# dependencies = ["vatuta>=0.7.0,<1.0"]\n# ///\n',
        encoding="utf-8",
    )
    with patch.object(audit_pep723, "run_pip_audit") as mock_audit:
        rc = audit_pep723.main(["--root", str(tmp_path)])
    assert rc == 0
    mock_audit.assert_not_called()


def test_main_invokes_pip_audit_for_external_deps(tmp_path: Path) -> None:
    """Invoke pip-audit with ignore flags and passthrough args for external deps."""
    script = tmp_path / "ext.py"
    script.write_text(
        '# /// script\n# dependencies = ["requests>=2.31.0"]\n# ///\n',
        encoding="utf-8",
    )
    ignore_file = tmp_path / ".pip-audit-ignore"
    ignore_file.write_text("CVE-2025-69872\n", encoding="utf-8")

    mock_proc = MagicMock(returncode=0)
    with patch.object(audit_pep723.subprocess, "run", return_value=mock_proc) as mock_run:
        rc = audit_pep723.main(["--root", str(tmp_path), "--ignore-file", str(ignore_file), "--desc"])

    assert rc == 0
    mock_run.assert_called_once()
    cmd = mock_run.call_args.args[0]
    assert "-m" in cmd and "pip_audit" in cmd
    assert "-r" in cmd
    assert "--ignore-vuln" in cmd and "CVE-2025-69872" in cmd
    assert "--desc" in cmd
