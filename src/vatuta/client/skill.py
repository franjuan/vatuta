"""Client commands for listing and installing bundled Vatuta Agent Skills."""

import importlib.resources
import json
import shutil
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Optional

import typer
import yaml
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="List and install bundled Vatuta Agent Skills.")
console = Console()

_TARGET_DIRS: dict[str, str] = {
    "agents": ".agents/skills",
    "claude": ".claude/skills",
    "cursor": ".cursor/skills",
    "codex": ".codex/skills",
}


def _skills_root() -> Traversable:
    """Return the root directory containing bundled skill folders."""
    bundled = importlib.resources.files("vatuta").joinpath("_bundled_skills")
    if bundled.is_dir():
        return bundled
    checkout = Path(__file__).resolve().parents[3] / "skills"
    if checkout.is_dir():
        return checkout
    raise FileNotFoundError("Bundled skills directory could not be located.")


def _parse_skill_metadata(skill_md: Traversable) -> dict[str, str]:
    text = skill_md.read_text(encoding="utf-8")
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}
    raw = yaml.safe_load(parts[1]) or {}
    if not isinstance(raw, dict):
        return {}
    return {
        "name": str(raw.get("name", "")),
        "description": str(raw.get("description", "")).strip(),
    }


def _discover_skills() -> list[dict[str, str]]:
    root = _skills_root()
    skills: list[dict[str, str]] = []
    for entry in sorted(root.iterdir(), key=lambda item: item.name):
        if not entry.is_dir():
            continue
        skill_md = entry.joinpath("SKILL.md")
        if not skill_md.is_file():
            continue
        meta = _parse_skill_metadata(skill_md)
        skills.append(
            {
                "name": meta.get("name") or entry.name,
                "directory": entry.name,
                "description": meta.get("description", ""),
            }
        )
    return skills


def _copy_traversable(src: Traversable, dest: Path) -> list[str]:
    copied: list[str] = []
    dest.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir(), key=lambda entry: entry.name):
        if item.name == "__pycache__" or item.name.endswith((".pyc", ".pyo")):
            continue
        target = dest / item.name
        if item.is_dir():
            copied.extend(_copy_traversable(item, target))
        elif item.is_file():
            target.write_bytes(item.read_bytes())
            copied.append(str(target))
    return copied


def _resolve_install_base(project: bool, target: str, directory: Optional[Path]) -> Path:
    if directory is not None:
        if project or target != "agents":
            raise ValueError("--dir cannot be combined with --project or --target.")
        return directory.expanduser()
    rel = _TARGET_DIRS.get(target)
    if rel is None:
        supported = ", ".join(sorted(_TARGET_DIRS))
        raise ValueError(f"Unknown target '{target}'. Supported targets: {supported}.")
    base = Path.cwd() if project else Path.home()
    return base / rel


@app.command("list")
def list_skills(
    output_format: str = typer.Option("text", "--format", help="Output format: text or json"),
) -> None:
    """List Agent Skills bundled with Vatuta."""
    if output_format not in {"text", "json"}:
        typer.echo("Format must be text or json.", err=True)
        raise typer.Exit(code=2)
    skills = _discover_skills()
    if output_format == "json":
        typer.echo(json.dumps({"skills": skills}, ensure_ascii=False))
        return
    table = Table(title="Bundled Vatuta Agent Skills")
    table.add_column("Name", style="cyan")
    table.add_column("Description")
    for skill in skills:
        table.add_row(skill["name"], skill["description"])
    console.print(table)


@app.command("install")
def install_skill(
    name: str = typer.Argument("vatuta-policy", help="Name of the bundled skill to install"),
    project: bool = typer.Option(False, "--project", help="Install into the current project instead of user home"),
    target: str = typer.Option("agents", "--target", help="Agent skill root: agents, claude, cursor, or codex"),
    directory: Optional[Path] = typer.Option(None, "--dir", help="Explicit parent directory for the installed skill"),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing installed skill directory"),
    output_format: str = typer.Option("text", "--format", help="Output format: text or json"),
) -> None:
    """Install a bundled Vatuta Agent Skill into a user or project skill directory."""
    if output_format not in {"text", "json"}:
        typer.echo("Format must be text or json.", err=True)
        raise typer.Exit(code=2)
    try:
        base_dir = _resolve_install_base(project, target, directory)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None

    matches = [item for item in _discover_skills() if item["name"] == name or item["directory"] == name]
    if not matches:
        typer.echo(f"Skill '{name}' not found.", err=True)
        raise typer.Exit(code=2)

    skill_entry = matches[0]
    src_dir = _skills_root().joinpath(skill_entry["directory"])
    dest_dir = base_dir / skill_entry["directory"]
    if dest_dir.exists():
        if not force:
            typer.echo(f"Skill directory '{dest_dir}' already exists. Re-run with --force to overwrite.", err=True)
            raise typer.Exit(code=1)
        shutil.rmtree(dest_dir)

    copied = _copy_traversable(src_dir, dest_dir)
    if output_format == "json":
        typer.echo(
            json.dumps(
                {"skill": skill_entry["name"], "destination": str(dest_dir), "files": copied},
                ensure_ascii=False,
            )
        )
        return
    console.print(f"[green]Installed skill '{skill_entry['name']}' to {dest_dir}[/green]")
