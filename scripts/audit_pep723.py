#!/usr/bin/env python3
"""Audit PEP 723 inline script dependencies with pip-audit."""

from __future__ import annotations

import argparse
import os
import re
import subprocess  # nosec B404
import sys
import tempfile
import tomllib
from pathlib import Path

PEP723_BLOCK_RE = re.compile(r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)\r?\n(?P<content>(^#(?: |$).*\r?\n)*?)^# ///$")
LOCAL_VATUTA_RE = re.compile(
    r"^vatuta(?:\s*\[[^\]]*\])?(?:\s*(?:[<>=!~@].*|;.*))?$",
    re.IGNORECASE,
)
DEFAULT_EXCLUDED_DIRS = frozenset(
    {
        ".agents",
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".specify",
        ".venv",
        "build",
        "dist",
        "node_modules",
        "pocs",
        "tests",
    }
)


def extract_pep723_dependencies(script_path: Path) -> list[str] | None:
    """Extract PEP 723 script dependencies from a Python file.

    Args:
        script_path (Path): Path to the Python script file.

    Returns:
        list[str] | None: List of dependency strings if a PEP 723 ``script``
            block is present, or ``None`` if the file has no PEP 723 block.
    """
    text = script_path.read_text(encoding="utf-8")
    matches = [m for m in PEP723_BLOCK_RE.finditer(text) if m.group("type") == "script"]
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"Multiple PEP 723 script blocks found in {script_path}")

    raw_lines = matches[0].group("content").splitlines()
    toml_body = "\n".join(line[2:] if line.startswith("# ") else line[1:] for line in raw_lines)
    metadata = tomllib.loads(toml_body)
    deps = metadata.get("dependencies", [])
    if not isinstance(deps, list) or not all(isinstance(item, str) for item in deps):
        raise ValueError(f"Invalid PEP 723 dependencies list in {script_path}")
    return deps


def find_pep723_scripts(root: Path, excluded_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS) -> list[Path]:
    """Find Python scripts containing PEP 723 metadata under ``root``.

    Args:
        root (Path): Directory to scan recursively.
        excluded_dirs (frozenset[str]): Directory names to skip.

    Returns:
        list[Path]: Sorted list of matching Python script paths.
    """
    scripts: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in excluded_dirs)
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            candidate = Path(dirpath) / filename
            if extract_pep723_dependencies(candidate) is not None:
                scripts.append(candidate)
    return scripts


def collect_external_dependencies(scripts: list[Path]) -> list[str]:
    """Collect deduplicated third-party PEP 723 dependencies across scripts.

    Local ``vatuta`` requirements are excluded because ``vatuta`` is audited
    directly in the project's Poetry environment and may not be on PyPI.

    Args:
        scripts (list[Path]): PEP 723 script paths to inspect.

    Returns:
        list[str]: Sorted unique external PEP 508 dependency strings.
    """
    external: set[str] = set()
    for script in scripts:
        deps = extract_pep723_dependencies(script) or []
        for dep in deps:
            stripped = dep.strip()
            if stripped and not LOCAL_VATUTA_RE.match(stripped):
                external.add(stripped)
    return sorted(external)


def load_ignore_flags(ignore_file: Path | None) -> list[str]:
    """Load ``--ignore-vuln`` CLI flags from a ``.pip-audit-ignore`` file.

    Args:
        ignore_file (Path | None): Optional path to ignore file.

    Returns:
        list[str]: Flattened list of ``--ignore-vuln`` arguments.
    """
    if ignore_file is None or not ignore_file.exists():
        return []
    flags: list[str] = []
    for raw_line in ignore_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        flags.extend(["--ignore-vuln", line])
    return flags


def run_pip_audit(
    dependencies: list[str],
    ignore_flags: list[str],
    extra_args: list[str],
) -> int:
    """Run ``pip-audit`` against a temporary requirements file.

    Args:
        dependencies (list[str]): External PEP 508 dependency specifications.
        ignore_flags (list[str]): ``--ignore-vuln`` arguments.
        extra_args (list[str]): Additional arguments forwarded to ``pip-audit``.

    Returns:
        int: Process exit code returned by ``pip-audit``.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8") as req_file:
        req_file.write("\n".join(dependencies) + "\n")
        req_file.flush()
        cmd = [sys.executable, "-m", "pip_audit", "-r", req_file.name, *ignore_flags, *extra_args]
        result = subprocess.run(cmd, check=False)  # nosec B603
        return result.returncode


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Parse CLI arguments and collect passthrough ``pip-audit`` flags.

    Args:
        argv (list[str] | None): Optional argument list (defaults to ``sys.argv``).

    Returns:
        tuple[argparse.Namespace, list[str]]: Parsed options and extra ``pip-audit`` args.
    """
    parser = argparse.ArgumentParser(
        description="Audit PEP 723 inline script dependencies with pip-audit.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Root directory to scan for PEP 723 scripts (default: current directory).",
    )
    parser.add_argument(
        "--ignore-file",
        type=Path,
        default=None,
        help="Optional .pip-audit-ignore file to pass as --ignore-vuln flags.",
    )
    return parser.parse_known_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Discover PEP 723 scripts and audit any external dependencies.

    Args:
        argv (list[str] | None): Optional argument list.

    Returns:
        int: Exit code (0 on success, non-zero if vulnerabilities are found).
    """
    args, extra_args = parse_args(argv)
    scripts = find_pep723_scripts(args.root)
    external_deps = collect_external_dependencies(scripts)

    if not external_deps:
        print(f"PEP 723 audit: checked {len(scripts)} script(s); " "no external dependencies beyond vatuta.")
        return 0

    print(f"PEP 723 audit: auditing {len(external_deps)} external dependency(ies) " f"from {len(scripts)} script(s).")
    ignore_flags = load_ignore_flags(args.ignore_file)
    return run_pip_audit(external_deps, ignore_flags, extra_args)


if __name__ == "__main__":
    raise SystemExit(main())
