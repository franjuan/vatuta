"""CLI client for Vatuta application.

Provides command-line interface for managing knowledge base and querying the RAG system.
"""

import logging
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from vatuta.client.policy import app as policy_app
from vatuta.client.skill import app as skill_app
from vatuta.entities.manager import EntityManager
from vatuta.llm.errors import LLMError
from vatuta.llm.provider import LLMProviderManager
from vatuta.models.config import ConfigLoader, QdrantConfig, RagConfig, VatutaConfig
from vatuta.utils.logging_config import setup_logging
from vatuta.utils.paths import load_secrets_env, resolve_config_path, resolve_log_config_path

# Lazily populated on first RAG command (kept at module level so unit tests can patch them).
QdrantDocumentManager: Any = None
RAGAgent: Any = None
ConfluenceSource: Any = None
JiraSource: Any = None
SlackSource: Any = None

logger = logging.getLogger(__name__)

app = typer.Typer(help="Vatuta - Virtual Assistant for Task Understanding, Tracking & Automation")
app.add_typer(policy_app, name="policy")
app.add_typer(skill_app, name="skill")
console = Console()


class State:
    """Application state container."""

    def __init__(
        self,
        config: VatutaConfig,
        data_dir: str = "data",
        verbose: bool = False,
        provider_manager: Optional[LLMProviderManager] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        """Initialize application state."""
        self.config = config
        self.data_dir = data_dir
        self.verbose = verbose
        self.provider_manager = provider_manager
        self.config_path = config_path


class SourceType(str, Enum):
    """Enum for supported data source types."""

    slack = "slack"
    jira = "jira"
    confluence = "confluence"


def get_ids_help() -> str:
    """Generate help string listing available source IDs from config."""
    config_path, _ = resolve_config_path()
    if config_path.is_file():
        try:
            cfg = ConfigLoader.load(str(config_path))
            ids = []
            if cfg.sources.slack:
                ids.extend([f"slack/{k}" for k in cfg.sources.slack.keys()])
            if cfg.sources.jira:
                ids.extend([f"jira/{k}" for k in cfg.sources.jira.keys()])
            if cfg.sources.confluence:
                ids.extend([f"confluence/{k}" for k in cfg.sources.confluence.keys()])

            if ids:
                return f"Filter by source ID. Configured: {', '.join(ids)}"
        except Exception:
            pass

    return "Filter by source ID (e.g. slack-main)"


def _missing_rag_extras_exit(exc: ImportError) -> None:
    """Print an actionable error and exit when optional RAG extras are not installed."""
    console.print(
        Panel(
            "[bold red]RAG dependencies are not installed.[/bold red]\n"
            "Install optional RAG extras with:\n"
            '  uv tool install "vatuta\\[rag]"   # or: pip install "vatuta\\[rag]"',
            title="[bold red]Missing Optional Dependency[/bold red]",
            border_style="red",
        )
    )
    raise typer.Exit(code=1) from exc


def _create_qdrant_manager(qdrant_cfg: Optional[QdrantConfig]) -> Any:
    """Lazily import QdrantDocumentManager and instantiate it for the given config."""
    if qdrant_cfg is None:
        console.print(
            Panel(
                "[bold red]Missing 'qdrant' section in configuration.[/bold red]\n"
                "Configure 'qdrant:' in your vatuta.yaml to run RAG commands.",
                title="[bold red]Configuration Error[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)
    cls = QdrantDocumentManager
    if cls is None:
        try:
            from vatuta.rag.qdrant_manager import QdrantDocumentManager as loaded_cls
        except ImportError as exc:
            _missing_rag_extras_exit(exc)
            raise  # unreachable
        cls = loaded_cls
    return cls(qdrant_cfg)


def _get_rag_agent_cls() -> Any:
    """Lazily import RAGAgent when needed."""
    cls = RAGAgent
    if cls is None:
        try:
            from vatuta.rag.agent import RAGAgent as loaded_cls
        except ImportError as exc:
            _missing_rag_extras_exit(exc)
            raise  # unreachable
        cls = loaded_cls
    return cls


def _get_source_class(source_type: str) -> Any:
    """Lazily import the requested source connector class."""
    overrides = {
        "slack": SlackSource,
        "jira": JiraSource,
        "confluence": ConfluenceSource,
    }
    cls = overrides.get(source_type)
    if cls is not None:
        return cls
    try:
        if source_type == "slack":
            from vatuta.sources.slack import SlackSource as slack_cls

            return slack_cls
        if source_type == "jira":
            from vatuta.sources.jira_source import JiraSource as jira_cls

            return jira_cls
        from vatuta.sources.confluence import ConfluenceSource as confluence_cls

        return confluence_cls
    except ImportError as exc:
        _missing_rag_extras_exit(exc)
        raise  # unreachable


def _require_rag_config(cfg: VatutaConfig) -> RagConfig:
    """Validate that the `rag` section is configured."""
    if cfg.rag is None:
        console.print(
            Panel(
                "[bold red]Missing 'rag' section in configuration.[/bold red]\n"
                "Configure 'rag:' in your vatuta.yaml to run LLM-backed RAG commands.",
                title="[bold red]Configuration Error[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)
    return cfg.rag


def _run_preflight_validation(cfg: VatutaConfig) -> LLMProviderManager:
    """Run startup pre-flight validation on configured LLM backends.

    Args:
        cfg: Loaded Vatuta configuration.

    Returns:
        Validated LLMProviderManager instance.

    Raises:
        typer.Exit: With code 1 if pre-flight validation fails.
    """
    rag_cfg = _require_rag_config(cfg)
    try:
        provider_manager = LLMProviderManager(rag_cfg)
        provider_manager.validate_backends()
        return provider_manager
    except LLMError as e:
        logger.critical("Startup pre-flight validation failed: %s", e)
        console.print(
            Panel(
                f"[bold red]Configuration/Authentication Error:[/bold red]\n{e}",
                title="[bold red]Startup Pre-flight Check Failed[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1) from e


@app.callback()
def main(
    ctx: typer.Context,
    config: Optional[str] = typer.Option(None, "--config", help="Path to configuration file"),
    log_config: Optional[str] = typer.Option(None, "--log-config", help="Path to logging configuration file"),
    data: str = typer.Option("data", "--data", help="Path to data directory"),
    verbose: bool = typer.Option(False, "--verbose", help="Enable verbose logging (DEBUG level)"),
) -> None:
    """Vatuta - Virtual Assistant for Task Understanding, Tracking & Automation."""
    resolved_log_config = resolve_log_config_path(log_config)
    setup_logging(
        config_path=str(resolved_log_config) if resolved_log_config else None,
        verbose=verbose,
        policy=ctx.invoked_subcommand == "policy",
    )
    load_secrets_env()

    resolved_config, is_explicit_config = resolve_config_path(config)
    try:
        cfg = ConfigLoader.load(str(resolved_config))
    except FileNotFoundError:
        if is_explicit_config or ctx.invoked_subcommand not in {"policy", "skill"}:
            raise
        cfg = VatutaConfig()

    # Ensure data directory exists only for non-policy commands so policy queries stay side-effect free
    if ctx.invoked_subcommand not in {"policy", "skill"}:
        Path(data).mkdir(parents=True, exist_ok=True)

    provider_manager = None if ctx.invoked_subcommand in {"policy", "skill"} else _run_preflight_validation(cfg)

    # Initialize state in context
    ctx.obj = State(
        config=cfg,
        data_dir=data,
        verbose=verbose,
        provider_manager=provider_manager,
        config_path=resolved_config,
    )


@app.command()
def reset(ctx: typer.Context) -> None:
    """Reset the Knowledge Base (Clear all documents)."""
    state: State = ctx.obj
    if typer.confirm("Are you sure you want to clear the entire Knowledge Base?", default=False):
        dm = _create_qdrant_manager(state.config.qdrant)
        dm.clear_all_documents()
        console.print("[green]Knowledge Base cleared successfully.[/green]")
    else:
        console.print("[yellow]Operation cancelled.[/yellow]")


@app.command()
def remove_documents(
    ctx: typer.Context,
    source: Optional[SourceType] = typer.Option(None, help="Filter by source type"),
    source_id: Optional[str] = typer.Option(None, help=get_ids_help()),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
) -> None:
    """Remove documents from the Knowledge Base with optional filtering."""
    state: State = ctx.obj
    dm = _create_qdrant_manager(state.config.qdrant)

    # Resolving source string
    s_val = source.value if source else None

    # Determine filter description
    criteria = []
    if s_val:
        criteria.append(f"source='{s_val}'")
    if source_id:
        criteria.append(f"source_id='{source_id}'")

    criteria_str = " AND ".join(criteria) if criteria else "ALL documents"

    # Confirm
    if not force:
        if not typer.confirm(f"Are you sure you want to delete {criteria_str}?"):
            console.print("[yellow]Operation cancelled.[/yellow]")
            return

    # Delete
    deleted = dm.delete_documents(source=s_val, source_instance_id=source_id)
    if deleted > 0:
        console.print(f"[green]Successfully deleted {deleted} documents matching {criteria_str}.[/green]")
    else:
        console.print(f"[yellow]No documents found matching {criteria_str} (or error occurred).[/yellow]")


def _get_enabled_sources(
    state: State, source_filter: Optional[str] = None, source_id_filter: Optional[str] = None
) -> List[tuple[str, str, Any]]:
    """Return list of enabled sources matching filters."""
    sources: List[tuple[str, str, Any]] = []
    cfg = state.config.sources

    def process_sources(source_type: str, source_dict: Dict[str, Any]) -> None:
        for sid, scfg in source_dict.items():
            if hasattr(scfg, "enabled") and not scfg.enabled:
                continue

            if source_filter and source_filter != source_type:
                continue
            if source_id_filter and source_id_filter != sid:
                continue

            sources.append((source_type, sid, scfg))

    if cfg.slack:
        process_sources("slack", cfg.slack)
    if cfg.jira:
        process_sources("jira", cfg.jira)
    if cfg.confluence:
        process_sources("confluence", cfg.confluence)

    return sources


def _ingest_docs(dm: Any, docs: list, chunks: list, source_name: str) -> None:
    if not docs:
        console.print(f"[yellow]No documents found for {source_name}.[/yellow]")
        return

    console.print(f"    Found {len(docs)} documents and {len(chunks)} chunks.")

    # Map docs by ID
    docs_by_id = {d.document_id: d for d in docs}

    # Add to Document Manager
    success = dm.add_chunk_records(chunks, docs_by_id)
    if success:
        console.print(f"[green]   Successfully ingested {source_name} data.[/green]")
    else:
        console.print(f"[red]   Failed to ingest {source_name} data.[/red]")


@app.command()
def load(
    ctx: typer.Context,
    source: Optional[SourceType] = typer.Option(None, help="Filter by source type"),
    source_id: Optional[str] = typer.Option(None, help=get_ids_help()),
) -> None:
    """Load data from local cache into the Knowledge Base."""
    state: State = ctx.obj
    dm = _create_qdrant_manager(state.config.qdrant)
    # Convert enum to string if present
    s_val = source.value if source else None
    sources = _get_enabled_sources(state, s_val, source_id)

    if not sources:
        console.print("[yellow]No enabled sources matches the filters.[/yellow]")
        return

    # Instantiate Entity Manager
    entities_path = state.config.entities_manager.storage_path or "data/entities.json"
    entity_manager = EntityManager(storage_path=entities_path)

    for stype, sid, scfg in sources:
        console.print(f"[bold blue]Loading {stype} ({sid}) from cache...[/bold blue]")

        try:
            source_cls = _get_source_class(stype)
            src = source_cls.create(config=scfg, data_dir=state.data_dir, entity_manager=entity_manager)
            docs, chunks = src.collect_cached_documents_and_chunks()
            _ingest_docs(dm, docs, chunks, stype)

        except Exception as e:
            console.print(f"[red]Error loading {stype}: {e}[/red]")
            if state.verbose:
                logger.exception("Load error")


@app.command()
def update(
    ctx: typer.Context,
    source: Optional[SourceType] = typer.Option(None, help="Filter by source type"),
    source_id: Optional[str] = typer.Option(None, help=get_ids_help()),
    no_cache: bool = typer.Option(False, "--no-cache", help="Force fresh fetch (ignore cache)"),
) -> None:
    """Update the Knowledge Base by fetching data from sources.

    Defaults to using cached data if available (incremental), use --no-cache to force fresh fetch.
    """
    state: State = ctx.obj
    dm = _create_qdrant_manager(state.config.qdrant)
    # Convert enum to string if present
    s_val = source.value if source else None
    sources = _get_enabled_sources(state, s_val, source_id)

    if not sources:
        console.print("[yellow]No enabled sources matches the filters.[/yellow]")
        return

    use_cached_data = not no_cache

    # Instantiate Entity Manager
    entities_path = state.config.entities_manager.storage_path or "data/entities.json"
    entity_manager = EntityManager(storage_path=entities_path)

    for stype, sid, scfg in sources:
        console.print(f"[bold blue]Updating {stype} ({sid})...[/bold blue]")

        try:
            source_cls = _get_source_class(stype)
            src = source_cls.create(config=scfg, data_dir=state.data_dir, entity_manager=entity_manager)
            checkpoint = src.load_checkpoint()

            with Progress(
                SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True
            ) as progress:
                progress.add_task(description=f"Fetching {stype}...", total=None)
                docs, chunks = src.collect_documents_and_chunks(checkpoint, use_cached_data=use_cached_data)

            _ingest_docs(dm, docs, chunks, stype)

        except Exception as e:
            console.print(f"[red]Error updating {stype}: {e}[/red]")
            if state.verbose:
                logger.exception("Update error")


def _display_stats(dm: Any) -> None:
    """Display KB stats before answering."""
    stats = dm.get_document_stats()
    table = Table(title="Knowledge Base Stats")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("Total Chunks", str(stats.get("total_documents", 0)))

    src_table = Table(title="Chunks by Source", show_header=False)
    for s, count in stats.get("sources", {}).items():
        src_table.add_row(s, str(count))

    console.print(table)
    console.print(src_table)


def _init_sources(state: State, entity_manager: EntityManager) -> List[Any]:
    """Initialize active sources matching config."""
    active_sources: List[Any] = []
    enabled_configs = _get_enabled_sources(state)

    for stype, sid, scfg in enabled_configs:
        try:
            source_cls = _get_source_class(stype)
            active_sources.append(
                source_cls.create(config=scfg, data_dir=state.data_dir, entity_manager=entity_manager)
            )
        except typer.Exit:
            raise
        except Exception as e:
            console.print(f"[yellow]Warning: Failed to initialize source {sid}: {e}[/yellow]")
    return active_sources


def _display_router_cot(router_cot_data: Dict[str, Any]) -> None:
    """Display the router chain of thought reasoning."""
    from rich.console import Group
    from rich.text import Text

    trace_elements: List[Any] = []

    # 1. Prompt
    if router_cot_data.get("prompt"):
        trace_elements.append(Text("Input Prompt:", style="bold underline"))
        trace_elements.append(Text(str(router_cot_data["prompt"]), style="dim"))
        trace_elements.append(Text(""))  # spacer

    # 2. Messages/Trace
    if router_cot_data.get("messages"):
        trace_elements.append(Text("Execution Trace:", style="bold underline"))
        trace_elements.append(Text(""))
        msgs = router_cot_data["messages"]

        if isinstance(msgs, list):
            for m in msgs:
                if isinstance(m, dict):
                    role = m.get("role", "unknown").upper()
                    content = m.get("content", "")

                    # Role header
                    trace_elements.append(Text(f"[{role}]", style="bold magenta"))
                    # Content with natural newlines
                    trace_elements.append(Text(str(content)))
                    trace_elements.append(Text(""))  # spacer between messages
                else:
                    trace_elements.append(Text(str(m)))
                    trace_elements.append(Text(""))
        else:
            trace_elements.append(Text(str(msgs)))

    console.print(
        Panel(
            Group(*trace_elements),
            title="[bold blue]Router Chain of Thought[/bold blue]",
            border_style="blue",
        )
    )


def _display_cot(result: Dict[str, Any], show_cot: bool, verbose: bool) -> None:
    """Display the reasoning and router chain of thought if requested."""
    if show_cot:
        if result.get("router_cot"):
            _display_router_cot(result["router_cot"])

        if result.get("generator_cot"):
            console.print(
                Panel(
                    result["generator_cot"],
                    title="[bold green]Generator Chain of Thought[/bold green]",
                    border_style="green",
                )
            )
        else:
            # Inform user why it's missing (empty rationale)
            console.print(
                Panel(
                    "[dim italic]No reasoning trace generated by the model.[/dim italic]",
                    title="[bold green]Generator Chain of Thought[/bold green]",
                    border_style="green",
                )
            )

    if show_cot or verbose:
        # Routing Summary (added by Agent in 'messages')
        routing_summary = result.get("routing_summary")

        if routing_summary:
            console.print(
                Panel(
                    routing_summary,
                    title="[bold blue]Routing Summary[/bold blue]",
                    border_style="blue",
                )
            )


def _display_sources(result: Dict[str, Any]) -> None:
    """Display retrieved sources using rich tables."""
    dynamic_query = result.get("dynamic_query")
    specific_docs = result.get("specific_docs", [])
    vector_docs = result.get("vector_docs", [])

    if dynamic_query:
        console.print("\n[bold cyan]Dynamic Query Filters Applied:[/bold cyan]")
        console.print(str(dynamic_query))

    table = Table(title="Retrieved Sources")
    table.add_column("#", style="dim")
    table.add_column("Type", style="bold")
    table.add_column("Title", style="bold")
    table.add_column("Source", style="blue")
    table.add_column("Preview")

    idx = 1
    for d in specific_docs:
        title = d.metadata.get("title") or d.metadata.get("source_doc_id") or "Untitled"
        src = d.metadata.get("source", "unknown")
        preview = d.page_content[:100].replace("\n", " ") + "..."
        table.add_row(str(idx), "[green]Specific[/green]", title, src, preview)
        idx += 1

    for d in vector_docs:
        title = d.metadata.get("title") or d.metadata.get("source_doc_id") or "Untitled"
        src = d.metadata.get("source", "unknown")
        preview = d.page_content[:100].replace("\n", " ") + "..."
        table.add_row(str(idx), "[magenta]Hybrid[/magenta]", title, src, preview)
        idx += 1

    console.print("\n")
    console.print(table)


@app.command()
def ask(
    ctx: typer.Context,
    question: str = typer.Argument(..., help="The question to ask"),
    k: int = typer.Option(4, "--k", help="Number of documents to retrieve"),
    max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="Maximum number of tokens for LLM generation"),
    show_sources: bool = typer.Option(False, "--show-sources", help="Display retrieved sources using rich tables"),
    show_stats: bool = typer.Option(False, "--show-stats", help="Display KB stats before answering"),
    show_cot: bool = typer.Option(False, "--show-cot", help="Display 'Chain of Thought' reasoning"),
) -> None:
    """Ask a question to the RAG system."""
    state: State = ctx.obj
    rag_cfg = _require_rag_config(state.config)
    if max_tokens is not None:
        generator_backend = rag_cfg.generator_backend
        if generator_backend in rag_cfg.llm_backends:
            rag_cfg.llm_backends[generator_backend].max_tokens = max_tokens

    dm = _create_qdrant_manager(state.config.qdrant)

    if show_stats:
        _display_stats(dm)

    try:
        # Initialize Entities Manager
        entities_path = state.config.entities_manager.storage_path or "data/entities.json"
        entity_manager = EntityManager(storage_path=entities_path)

        # Initialize Sources
        active_sources = _init_sources(state, entity_manager)

        agent_cls = _get_rag_agent_cls()
        agent = agent_cls(config=state.config, sources=active_sources, doc_manager=dm, retrieval_k=k)

        with agent:
            with Progress(SpinnerColumn(), TextColumn("[bold green]Thinking..."), transient=True) as progress:
                progress.add_task("think", total=None)
                result = agent.run(question)

        # Display Chain of Thought if requested
        _display_cot(result, show_cot, state.verbose)

        console.print(f"\n[bold]Question:[/bold] {question}")
        console.print(Panel(result["answer"], title="[bold green]Answer[/bold green]", border_style="green"))

        if show_sources:
            _display_sources(result)

    except LLMError as e:
        logger.critical("LLM runtime failure during execution: %s", e)
        console.print(
            Panel(
                f"[bold red]LLM Runtime Error:[/bold red]\n{e}",
                title="[bold red]Query Execution Failed[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1) from e
    except Exception as e:
        console.print(f"[red]Error answering question: {e}[/red]")
        if state.verbose:
            logger.exception("RAG Error")


@app.command()
def stats(ctx: typer.Context) -> None:
    """Show detailed knowledge base statistics."""
    state: State = ctx.obj
    dm = _create_qdrant_manager(state.config.qdrant)

    with Progress(SpinnerColumn(), TextColumn("[bold blue]Analyzing Knowledge Base..."), transient=True) as progress:
        progress.add_task("analyze", total=None)
        stats = dm.get_detailed_stats()

    # General Stats Table
    table = Table(title="Knowledge Base Overview")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("Total Chunks (Vectors)", str(stats.get("total_documents", 0)))
    table.add_row("Storage URL", stats.get("storage_directory", "Unknown"))
    console.print(table)
    console.print("\n")

    # Detailed Source Stats Table
    src_table = Table(title="Statistics by Source", show_lines=True)
    src_table.add_column("Source", style="bold green")
    src_table.add_column("Documents", justify="right")
    src_table.add_column("Chunks", justify="right")
    src_table.add_column("Avg Chunks/Doc", justify="right")
    src_table.add_column("Avg Chunk Size", justify="right")
    src_table.add_column("Avg Doc Size", justify="right")
    src_table.add_column("Total Size", justify="right")

    sources_data = stats.get("sources", {})
    if not sources_data:
        console.print("[yellow]No data found in Knowledge Base.[/yellow]")
        return

    def format_size(size_bytes: float) -> str:
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size_bytes < 1024.0:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.1f} PB"

    for source, data in sources_data.items():
        src_table.add_row(
            source,
            str(data["documents_count"]),
            str(data["chunks_count"]),
            f"{data['mean_chunks_per_document']:.1f}",
            f"{data['mean_chunk_size']:.0f} chars",
            f"{data['mean_document_size']:.0f} chars",
            format_size(data["total_size"]),
        )

    console.print(src_table)


if __name__ == "__main__":
    app()
