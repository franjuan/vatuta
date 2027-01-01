# Vatuta - Virtual Assistant for Task Understanding, Tracking & Automation

<div align="center">
  <img src="vatuta.png" alt="Vatuta Logo" width="180"/>

  <p><em>Virtual Assistant for Task Understanding, Tracking &amp; Automation</em></p>

  [![CI](https://github.com/franjuan/vatuta/actions/workflows/ci.yml/badge.svg)](https://github.com/franjuan/vatuta/actions/workflows/ci.yml)
  [![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)](https://www.python.org/)
  [![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)
  [![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-orange)](https://github.com/astral-sh/ruff)
  [![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)
  [![Managed by Poetry](https://img.shields.io/badge/managed%20by-poetry-blueviolet)](https://python-poetry.org/)
  [![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
  [![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)](https://python.langchain.com/)
  [![Qdrant](https://img.shields.io/badge/Qdrant-FD5255?logo=qdrant&logoColor=white)](https://qdrant.tech/)
  [![DSPy](https://img.shields.io/badge/DSPy-276DC3?logo=python&logoColor=white)](https://github.com/stanfordnlp/dspy)
</div>

---

Vatuta is a **personal portfolio proof of concept** exploring how AI agents and skills can support
engineering managers and simplify project management. It brings together utilities that make relevant
information easier to access, reduce repetitive work, and help managers assess the accuracy and
consistency of the information they rely on.

From retrieving context across sources such as Jira, Confluence, and Slack to checking work against
defined policies, Vatuta explores practical ways to support informed decisions and everyday
management workflows.

> **Why Vatuta?** Management comes with constant demands for context, coordination, and follow-up.
> Vatuta explores how agentic tools can ease that pressure, giving managers more time and attention
> for the people, decisions, and work that matter most.

📖 **Project Articles**:

- [Vatuta, a RAG for managers](https://bytesandchips.com/2026/04/26/vatuta-a-rag-for-managers/): Introductory post
detailing the motivation, implementation, and challenges of the project.
- [Vatuta 0.2.0, some improvements](https://bytesandchips.com/2026/07/03/vatuta-0-2-0-some-improvements/): Updates
to version 0.2.0, including hybrid search, ingestion metrics, and dependency updates.
- [Vatuta 0.3.0, supercharging RAG with MCP tools and hardening with container sandboxing](https://bytesandchips.com/2026/08/20/vatuta-0-3-0-supercharging-rag-with-mcp-tools-and-hardening-with-container-sandboxing/): Updates <!-- markdownlint-disable-line MD013 -->
to version 0.3.0, introducing Model Context Protocol (MCP) tools and container sandboxing.
- [Vatuta 0.5.1: some technical debt improvements](https://bytesandchips.com/2026/10/17/vatuta-0-5-1-some-technical-debt-improvement/): Updates <!-- markdownlint-disable-line MD013 -->
to version 0.5.1, introducing Spec-Kit for SDD, LiteLLM integration, and token-saving tools (RTK and Headroom).

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [Policy Controls](#policy-controls)
- [Installation](#installation)
- [Configuration](#configuration)
- [Integrations](#integrations)
- [Project Structure](#project-structure)
- [Development](#development)
- [Contributing](#contributing)
- [Release Notes](RELEASE.md)
- [License](#license)

---

## Features

### Data ingestion & knowledge base

- 🎫 **Jira** — tickets, comments, history, and changelogs with semantic chunking strategies
- 📄 **Confluence** — spaces and pages with full HTML-to-Markdown conversion
- 💬 **Slack** — channels, threads, DMs and group DMs with rate-limit-aware ingestion
- 🦊 **GitLab** — issues and MRs *(PoC)*
- 📅 **Google Calendar** — events and schedules *(work in progress)*
- ⚡ Incremental updates with checkpointing and caching (no full re-ingestion)
- 📏 Dynamic chunk size limits automatically capped by the embedding model's capacity to prevent truncation
- 👤 **Global Entity Manager** — resolves the same entity (users right now) across Jira,
  Confluence and Slack *(work in progress)*

### Query & retrieval

- 🔍 **Hybrid search** (Semantic + BM25 Lexical) over all your sources simultaneously
- 🗂️ Metadata filtering and selection of sources
- 🔀 Dynamic routing for applying filtering or collecting documents as interpreted from query
- 🧠 LangGraph-powered RAG agent with tool-based retrieval
- 🔌 **MCP Integration** dynamically expands agent capabilities with Model Context Protocol servers
- 🌐 Provider-independent LLM abstraction powered by **LiteLLM** and **DSPy** (Google Gemini, Anthropic, OpenAI, etc.)
- 🔀 Independent model assignment for query routing (`router_backend`) vs response generation (`generator_backend`)
- 🛡️ Startup pre-flight validation preventing runtime failures on missing credentials or malformed model identifiers
- 📊 Configurable `k` parameter and source-display for transparent answers

### Observability

- 📈 Prometheus metrics for every source and retrieval operation

### Developer experience

- 🏗️ Typed codebase with strict mypy, Ruff, and Black enforcement
- 🔒 Security checks: Bandit, Semgrep, pip-audit, detect-secrets
- 🪝 Pre-commit hooks and GitHub Actions CI pipeline
- 📐 **Spec-Kit** — Specification-Driven Development (SDD / BDD-style user stories and acceptance criteria)
- ✂️ **RTK (Rust Token Killer)** — CLI proxy filtering terminal outputs to reduce AI agent context tokens
- 📜 **Project Constitution** — Formally codified principles, architecture boundaries, and security standards
- 🛡️ **Security Policy** — Private vulnerability reporting via GitHub Advisories with a 7-day response SLA

---

## Architecture

```mermaid
graph TB
    subgraph CLI["CLI (Typer + Rich)"]
        UQ[User Query]
        IC[Ingestion command]
    end

    subgraph Agent["RAG Agent (LangGraph)"]
        AG[Agent Router]
        LLM["Unified LLM Abstraction (LiteLLM)<br>Gemini · Claude · GPT · Bedrock · Local"]
        AG --> LLM
    end

    subgraph Retrieval["Retrieval Layer"]
        RE[RAG Engine]
        DM[Document Manager]
        RE --> DM
    end

    subgraph Storage["Storage Layer"]
        QD[(Qdrant<br>Vector DB)]
        EN[(entities.json<br>Global Identities)]
        RW[(JSONL.gz<br>Raw Source Cache)]
    end

    subgraph Ingestion["Ingestion Layer (Sources)"]
        EM[Entity Manager]
        JR[Jira Source]
        CF[Confluence Source]
        SL[Slack Source]
    end

    UQ --> AG
    IC --> Ingestion
    AG --> RE
    DM --> QD
    JR --> EM
    CF --> EM
    SL --> EM
    EM --> EN
    JR --> RW
    CF --> RW
    SL --> RW
    JR --> DM
    CF --> DM
    SL --> DM
```

Three main layers:

| Layer | Components | Purpose |
| ----- | ---------- | ------- |
| **Ingestion** | Sources + Entity Manager + Document Manager | Fetch, parse, resolve identities, chunk, and store sources of data |
| **Storage** | Qdrant (vectors) + JSONL cache + entities.json | Persistent vector index and raw data for queries |
| **Query** | RAG Engine + LangGraph Agent + LLM | Semantic search and natural language answers |

---

## Tech Stack

| Category | Technology | Role |
| -------- | ---------- | ---- |
| AI Framework | [LangChain](https://github.com/langchain-ai/langchain), [LangGraph](https://github.com/langchain-ai/langgraph) | Agent orchestration and RAG chains |
| Prompt Engineering | [DSPy](https://github.com/stanfordnlp/dspy) | Prompt formalization and optimization |
| LLM Abstraction | [LiteLLM](https://litellm.ai/) | Provider-agnostic gateway (Gemini, Claude, GPT, Bedrock, Ollama) |
| Tool Integrations | [Model Context Protocol (MCP)](https://modelcontextprotocol.io/), [json-schema-to-pydantic](https://pypi.org/project/json-schema-to-pydantic/) | Dynamic external tool discovery and safe schema parsing |
| Vector Database | [Qdrant](https://qdrant.tech/qdrant-vector-database/) | Semantic document storage and search |
| Embeddings | [Sentence Transformers](https://sbert.net/) | Local embedding generation (no API cost) |
| NLP | [spaCy](https://spacy.io/) | Intelligent text chunking |
| Data Sources | Jira, Confluence, Slack, GitLab, Google APIs | Knowledge ingestion |
| CLI | [Typer](https://typer.tiangolo.com/) + [Rich](https://github.com/Textualize/rich) | Interactive command-line interface |
| Observability | [Prometheus](https://prometheus.io/) | Metrics for ingestion and retrieval |
| Dependency Mgmt | [Poetry](https://python-poetry.org/) | Package and virtualenv management |
| Task Automation | [Just](https://github.com/casey/just) | Developer task runner |
| Linting | [Ruff](https://github.com/astral-sh/ruff), [mypy](https://mypy-lang.org/) | Code quality and type checking |
| Security | [Bandit](https://github.com/PyCQA/bandit), [Semgrep](https://github.com/semgrep/semgrep), [pip-audit](https://github.com/pypa/pip-audit), [detect-secrets](https://github.com/Yelp/detect-secrets) | Static analysis and vulnerability scanning |
| CI/CD | [GitHub Actions](https://github.com/features/actions) | Automated testing, linting, and SBOM generation |
| Spec-Driven Dev | [Spec-Kit](https://github.com/github/spec-kit) | Specification-driven development (SDD/BDD) and task breakdown |
| Token Optimization | [RTK](https://github.com/rtk-ai/rtk) | CLI proxy for token savings with AI coding assistants |
| Token Optimization | [Headroom](https://github.com/headroomlabs-ai/headroom) | LLM proxy provider for token savings with AI coding assistants |

---

## Quick Start

> These steps get Vatuta **running as a user** — querying your tools from the CLI.
> If you want to contribute or develop, see [Installation](#installation) instead.

### Prerequisites

| Tool | Version | Notes |
| ---- | ------- | ----- |
| [Python](https://www.python.org/) | >= 3.12, < 3.14 | Tested up to 3.13 (Python 3.14 capped due to missing pre-compiled `spaCy` wheels on PyPI) |
| [Poetry](https://python-poetry.org/) | >= 1.8 | Dependency and virtualenv management |
| [Just](https://github.com/casey/just) | any | Task runner |
| [Docker](https://www.docker.com/) | any | Optional — only needed to run Qdrant locally (see [qdrant_setup.md](docs/qdrant_setup.md)) |

You will also need credentials for:

- **Data sources** — API keys for the tools you want to ingest (Jira, Confluence, Slack, etc.)
- **LLM backend** — at least one of: AWS Bedrock credentials, Google Gemini API key, or Anthropic API key

See [Configuration](#configuration) for the full list of required variables.

### Steps

```bash
# 1. Clone the repository
git clone git@github.com:franjuan/vatuta.git
cd vatuta

# 2. Configure your credentials
#    Copy the template and fill in your API keys (Jira, Confluence, Slack, LLM backend, etc.)
cp env.example .env
# Edit .env — just loads it automatically, no manual source needed

# 3. Install runtime dependencies
#    Creates the virtualenv, installs packages, and downloads the spaCy NLP model
just install

# 4. Start the vector database
#    Skip this step if you already have a Qdrant instance running elsewhere
just qdrant-start

# 5. Configure your data sources
#    Tell Vatuta which Jira projects, Confluence spaces, and Slack channels to ingest
cp config/vatuta.yaml.example config/vatuta.yaml
# Edit config/vatuta.yaml to enable and configure your sources

# 6. Ingest data from your sources
#    Fetches documents, chunks them, embeds them, and stores vectors in Qdrant
just load-sources

# 7. Ask a question
#    Runs the assistant with --show-sources and --show-stats flags (defined in justfile)
just assistant "What tickets are blocking the release?" 20
```

---

## Policy Controls

### One-line installation (CLI & Agent Skill)

Install only the lightweight Policy Checker core (`vatuta`) or include the full RAG & ingestion stack
(`vatuta[rag]`):

```bash
# Lightweight CLI + Policy Checker core
uv tool install vatuta           # or: pipx install vatuta

# Full CLI including RAG, Qdrant, and ingestion sources
uv tool install "vatuta[rag]"

# Zero-install execution
uvx vatuta policy query --help

# Install the vatuta-policy Agent Skill across AI coding agents
npx skills add franjuan/vatuta --skill vatuta-policy
# Or install the skill bundled with the vatuta CLI:
vatuta skill install             # installs to ~/.agents/skills/vatuta-policy (--project / --target supported)
```

Configure `policy.evidence_tools` and read-only MCP servers (`docker_stdio` containers or pre-running
`streamable_http` endpoints) in `~/.config/vatuta/config.yaml` (or repo-local `config/vatuta.yaml`), then create and
check controls. Queries use local YAML files and require no LLM credentials or network access. Compiled DSPy prompt
artifacts load from `src/vatuta/policy/compiled/` by default (overridable via `policy.compiled_prompts_dir`).

```bash
vatuta policy create --policy-file policy.md --policy-id release --format json
vatuta policy query --id 'release-*' --format json
vatuta policy execute --id 'release-*' --parameters '{"repository":"org/repo"}' --format json
vatuta policy sources --format json            # offline MCP source catalog (--probe for live schemas)
vatuta policy doctor --format json             # offline readiness checks (--live for MCP/LLM handshake)
vatuta policy trace <invocation_id> --format json  # compact summary (--stage <name> or --full)
vatuta policy check "Check the release controls for org/repo" --format json
```

Controls and traces follow XDG defaults (`~/.local/share/vatuta/controls` and `~/.local/state/vatuta/traces`),
automatically stay inside `./.vatuta/controls` and `./.vatuta/traces` when a workspace `.vatuta/` directory exists,
and preserve legacy `./data/controls` and `./logs/policy` paths in repository checkouts. Pass `--controls-dir`,
`--output-dir`, `--trace-dir`, or `$VATUTA_HOME` to override. The tracked
[vatuta-policy Agent Skill](skills/vatuta-policy/SKILL.md) exposes `query`, `execute`, `create`, `sources`,
`doctor`, and `trace` via the CLI or PEP 723 fallback scripts.
See [Policy Checker Design](docs/policy-checker/design.md), the
[DSPy Evaluation & GEPA Optimization Guide](docs/policy-checker/dspy-optimization.md), and the
[Policy Demo Case Study](pocs/policy_demo/dspy-optimization-case-study.md) for architecture and offline optimization
details.

## Installation

> These steps set up a **full development environment** for contributing to or extending Vatuta.
> If you just want to run the app, follow the [Quick Start](#quick-start) instead.

### Additional prerequisites

On top of the [Quick Start prerequisites](#prerequisites):

| Tool | Version | Notes |
| ---- | ------- | ----- |
| [direnv](https://direnv.net/) | any | Optional — auto-activates the Poetry virtualenv on `cd` |
| [pre-commit](https://pre-commit.com/) | any | Optional — required to contribute |
| [RTK](https://github.com/rtk-ai/rtk) | >= 0.1 | Optional (Recommended) — CLI proxy to reduce AI agent context tokens |

### Development setup

```bash
# Clone the repository
git clone git@github.com:franjuan/vatuta.git
cd vatuta

# (Optional) Auto-activate the Poetry virtualenv when entering the directory
# Note: .env is already loaded by just — direnv only adds virtualenv auto-activation
direnv allow

# Install all dependencies including dev tools (linters, type checkers, test suite)
just setup

# (Optional) Install pre-commit hooks
#    Runs linters, type checks, and security scans automatically before each commit
just pre-commit-install

# (Optional) Install and initialize RTK (Rust Token Killer) for AI assistant workflows
# Quick install (Linux/macOS):
curl -fsSL https://raw.githubusercontent.com/rtk-ai/rtk/master/install.sh | sh
# Or via Cargo: cargo install --git https://github.com/rtk-ai/rtk
# Initialize configuration for your preferred AI agent / IDE (e.g. Antigravity):
rtk init --agent antigravity
```

---

## Configuration

Vatuta uses **two configuration files** that work together:

### 1. `.env` — Credentials and secrets

Copy `env.example` to `.env` and fill in your credentials:

```bash
cp env.example .env
```

| Variable | Required | Description |
| -------- | -------- | ----------- |
| **LLM backends** | | |
| `*_API_KEY` etc. | Required | API keys and config for your chosen provider(s) as required by LiteLLM (e.g., `OPENAI_API_KEY`, `GEMINI_API_KEY`). |
| **Data sources** | | |
| `JIRA_USER` | For Jira/Confluence | Atlassian account email |
| `JIRA_API_TOKEN` | For Jira/Confluence | Atlassian API token |
| `SLACK_BOT_TOKEN` | For Slack | Bot token (`xoxb-...`) |
| **Infrastructure** | | |
| `QDRANT_API_KEY` | Recommended | Leave empty for unauthenticated local dev |
| **Application** | | |
| `LOG_LEVEL` | No | Log verbosity. Default: `INFO` |

> **Note:** Source URLs, project keys, spaces, and channel lists live in `config/vatuta.yaml`, not in `.env`.
> See the next section for details.

### 2. `config/vatuta.yaml` — Application configuration

Copy the example and edit:

```bash
cp config/vatuta.yaml.example config/vatuta.yaml
```

```yaml
# LLM backend selection (see docs/models.md for full configuration reference)
rag:
  llm_backends:
    gemini_fast:
      model: "gemini/gemini-3.8-flash"
      temperature: 0.1
      max_tokens: 1024
    gemini_pro:
      model: "gemini/gemini-3.1-pro-preview"
      temperature: 0.7
      max_tokens: 4096

  router_backend: "gemini_fast"
  generator_backend: "gemini_pro"

# Cross-source identity resolution storage
entities_manager:
  storage_path: "data/entities.json"

# Qdrant vector database
qdrant:
  url: "http://localhost:6333"
  collection_name: "vatuta_documents"
  embeddings_model: "intfloat/multilingual-e5-small"

# Sources to ingest
sources:
  slack:
    slack-main:
      enabled: true
      workspace_domain: "https://your-workspace.slack.com"
      channel_types:
        - "public_channel"
        - "private_channel"
        - "im"
        - "mpim"
      initial_lookback_days: 30
      channel_window_minutes: 60
      user_cache_path: "data/slack/slack-main/slack_users_cache.json"
      user_cache_ttl_seconds: 7 * 24 * 60 * 60
      chunk_embedding_model: "intfloat/multilingual-e5-small"

  jira:
    jira-main:
      enabled: true
      url: "https://your-domain.atlassian.net"
      projects: ["PROJECT1", "PROJECT2"]
      chunk_embedding_model: "intfloat/multilingual-e5-small"

  confluence:
    confluence-main:
      enabled: true
      url: "https://your-domain.atlassian.net"
      spaces: ["SPACE1"]
      initial_lookback_days: 30

# Model Context Protocol (MCP) servers (tools for RAG agent)
mcp_servers:
  everything:
    image: "mcp/everything"
    auto_pull: true
    allow_network: false
    read_only: true
    allowed_tools:
      - "^add$"
  wikipedia:
    image: "mcp/wikipedia-mcp"
    auto_pull: true
    allow_network: true
    read_only: true
    args:
      - "--language"
      - "en"
      - "--transport"
      - "stdio"
    env_passthrough:
      - WIKIPEDIA_ACCESS_TOKEN
    allowed_tools:
      - "^search_wikipedia$"
      - "^get_summary$"
```

For detailed per-source configuration, see [docs/integrations.md](docs/integrations.md).
For MCP server security policy and architecture, see [docs/mcp.md](docs/mcp.md).

---

## Integrations

Vatuta ingests data from multiple sources into a shared Qdrant vector collection. All sources support:

- ✅ Vector-based semantic search
- ✅ Incremental updates with checkpointing (no full re-ingestion)
- ✅ Cross-source identity resolution via the [Entity Manager](docs/entity_manager.md)
- ✅ Configurable date ranges and filters
- ✅ Prometheus metrics

| Integration | Status | Doc |
| ----------- | ------ | --- |
| Jira | ✅ Stable | [docs/sources/jira.md](docs/sources/jira.md) |
| Confluence | ✅ Stable | [docs/sources/confluence.md](docs/sources/confluence.md) |
| Slack | ✅ Stable | [docs/sources/slack.md](docs/sources/slack.md) |
| GitLab | 🧪 PoC | — |
| Google Calendar | 🚧 In Progress | — |

For full setup and usage instructions, see [docs/integrations.md](docs/integrations.md).

### Model Context Protocol (MCP)

Vatuta acts as a fully-featured MCP Client, allowing it to seamlessly integrate with any external Model Context
Protocol server via isolated Docker containers. This enables the RAG agent to dynamically discover and execute
external tools (e.g., web search, database querying, calculations, GitHub integration) during the routing phase
without requiring custom code.

See [docs/mcp.md](docs/mcp.md) for full setup instructions, configuration details, and the security architecture.

### Qdrant Vector Database

Vatuta requires a running Qdrant instance.

You can use your own instance or the one managed via Docker through `just` commands:

```bash
just qdrant-start      # Start the container
just qdrant-status     # Check status
just qdrant-dashboard  # Open the web UI at http://localhost:6333/dashboard
just qdrant-stop       # Stop the container
```

See [docs/qdrant_setup.md](docs/qdrant_setup.md) for full setup and troubleshooting.

---

## Project Structure

```text
vatuta/
├── src/
│   └── vatuta/
│       ├── client/    # CLI entry point (Typer app: policy, skill, RAG commands)
│       ├── entities/  # Global Entity Manager (cross-source identity resolution)
│       ├── llm/       # Centralized LLM provider abstraction and DSPy LM builder
│       ├── mcp/       # MCP server runtime (hardened Docker stdio + Streamable HTTP)
│       ├── metrics/   # Prometheus metrics collectors
│       ├── models/    # Pydantic data models (Document, Chunk, Config)
│       ├── policy/    # Policy validation engine, DSPy signatures, compiled prompts
│       ├── rag/       # RAG engine, LangGraph agent, Qdrant manager, tools
│       ├── sources/   # Data source connectors (Jira, Confluence, Slack, GitLab)
│       └── utils/     # Shared utilities (paths, logging, async runner, cache)
├── skills/            # Agent Skills (vatuta-policy, bundled into wheel)
├── evals/             # Offline DSPy evaluation and GEPA optimization harness
├── tests/             # Unit tests (pytest)
├── docs/              # Documentation
│   ├── policy-checker/# Policy validation engine design, ADRs, and DSPy guide
│   └── sources/       # Per-source design decisions and configuration reference
├── config/            # vatuta.yaml and vatuta.yaml.example
├── pocs/              # Proof-of-concept and experimental scripts
├── scripts/           # Development and CI helper scripts (e.g., PEP 723 audit)
├── data/              # Local data storage (Qdrant, JSONL cache, entities)
├── logs/              # Application logs
├── .specify/          # Spec-Kit templates, scripts, and specification workflows (SDD/BDD)
├── .github/workflows/ # GitHub Actions CI pipeline
├── justfile           # Task automation commands
├── pyproject.toml     # Poetry configuration, tool settings
├── poetry.lock        # Locked dependencies versions
├── .pre-commit-config.yaml # Pre-commit hooks configuration
├── .secrets.baseline  # Baseline for detect-secrets
├── .pip-audit-ignore  # Ignored vulnerabilities for pip-audit
├── .markdownlint.json # Markdown style rules
├── .markdownlintignore # Markdown lint exclusions
├── .envrc             # direnv environment loading script
├── pyrefly.toml       # LSP settings
├── AGENTS.md          # AI Assistant coding instructions
├── CONTRIBUTING.md    # Contribution guidelines
├── SECURITY.md        # Security policy and vulnerability reporting
├── LICENSE            # Open source license
├── THIRD_PARTY.md     # Third-party licenses
└── env.example        # Environment variables template
```

---

## Development

### Common commands

```bash
# Setup & Environment
just setup                            # Complete dev setup (deps + spaCy)
just clean                            # Clean up temporary/cache files
just reset                            # Full reset (removes venv + temp files)

# Running & Ingestion
just vatuta-help                      # Show vatuta help
just assistant query="..." k="20"     # Query with explicit parameters
just load-sources                     # Ingest data from all enabled sources
just qdrant-start                     # Start Qdrant local vector db instance

# Testing & Code Quality
just check                            # Run all checks (lint + format-check + test)
just test                             # Run the test suite
just test-coverage                    # Run tests with HTML coverage report
just format                           # Auto-format code (Black + Ruff + isort)
just lint                             # Run linters (Ruff, mypy, detect-secrets)
just pre-commit                       # Run all pre-commit hooks manually
just cc                               # Generate cyclomatic complexity report

# Tooling & Info
just dep-path [dep]                   # Analyze dependency chains
just --list                           # See all available project commands
```

### Environment management (direnv)

With [direnv](https://direnv.net/) enabled, the `.env` file and Poetry virtualenv are activated
automatically when you `cd` into the project — no manual `poetry shell` or `source .env` needed.

```bash
direnv allow   # Enable once after cloning
```

### Code quality pipeline

The project enforces quality through pre-commit hooks and GitHub Actions:

| Tool | Purpose |
| ---- | ------- |
| **Black** | Code formatting |
| **Ruff** | Fast linting (E, W, F, I, C, B rules) |
| **isort** | Import ordering |
| **mypy** | Static type checking (strict mode) |
| **pydocstyle** | Docstring validation (Google convention) |
| **Bandit** | Security static analysis (SAST) |
| **Semgrep** | Advanced SAST rules |
| **pip-audit** | Dependency CVE scanning (Poetry env + PEP 723 scripts via `scripts/audit_pep723.py`) |
| **Radon / Xenon** | Cyclomatic complexity enforcement |
| **jscpd** | Code duplication detection |
| **detect-secrets** | Secret leak prevention |
| **CodeQL** | GitHub Advanced Security scanning |

### Running tests

```bash
just test                # All tests
just test -v             # Verbose
just test-coverage       # With HTML coverage report (htmlcov/)
```

### Specification-Driven Development (Spec-Kit)

Feature development in Vatuta follows Specification-Driven Development (SDD / BDD):

- Feature specifications, acceptance criteria, and task checklists are managed under `.specify/`.
- Architectural decisions, technical boundaries, and security standards are governed by the
  [Vatuta Constitution](.specify/memory/constitution.md).
- AI coding agents execute structured workflows via specialized skills (`speckit-specify`, `speckit-plan`,
  `speckit-tasks`, `speckit-implement`).

---

## Future Improvements

The current project is a proof of concept. The following areas represent key opportunities for future enhancement:

- **Personal-Data Protection**: Define and implement detection and redaction of personal data in traces,
  results, and error messages across the project.

- **Real-Time Ingestion**: Transitioning from scheduled batch processing to event-driven streaming would enable
  proactive, real-time responses to new data.

- **Source Citations**: Enforcing direct linking to original sources in the LLM prompt would improve response
  auditability and reduce hallucinations.

- **Reranking Over Filtering**: Instead of dropping chunks with missing metadata prior to search, implement a
  reranking step to preserve potentially relevant documents in the context.

- **GraphRAG Implementation**: Explore GraphRAG to better handle broad queries, relationships between entities,
  and aggregations that currently overwhelm the standard vector RAG approach.

- **Unsupervised Topic Classification**: Automatically categorize queries and document chunks by topic to enhance
  filtering and reranking accuracy.

- **Testing & Validation**: Expand unit test coverage and implement robust validation mechanisms across the
  codebase.

- **Automated Prompt Optimization**: Policy Checker signatures support offline evaluation and `GEPA` optimization in
  `evals/policy/`; extending the same pipeline to RAG (`src/rag/`) remains future work.

- **Policy DSL Static AST Introspection**: Extend `compile_jsonata` (`src/policy/expressions.py`) with static AST
  symbol validation against `jsonata-python`'s live function bindings, root-identifier checks (`allowed_roots`), and
  source-position compiler diagnostics instead of manual prompt warnings.

- **Self-Supervised Compiler Repair Memory**: Automatically persist verified `(attempt_1 failure -> attempt_k pass)`
  compiler repairs across runs without human labels (building on stage-local self-repair and `--mine-repairs`
  trajectory mining in `evals/policy/`).

- **Proactive Agents**: Evolve the assistant from a reactive query-responder to a proactive agent capable of
  responding to system triggers or scheduled events.

- **Comprehensive Security Analysis**: Supplement existing static and dependency scans with a thorough evaluation
  against the OWASP Top 10 for LLMs and Generative AI.

- **Slack Channel Filtering**: Expose the existing internal support for filtering Slack ingestion by specific
  `channel_ids` through the application configuration and CLI.

- **Entity Manager Overhaul**: Completely review and refactor the cross-source identity resolution architecture.

- **Python 3.14 & spaCy Upgrade**: Update `spacy` dependency constraint and uncap Python version to `<3.15` as soon
  as `cp314` pre-compiled wheels are published on PyPI.

- **Diskcache Vulnerability Remediation**: Revisit ignored vulnerability `CVE-2025-69872` (or related `diskcache`
  issues in `.pip-audit-ignore`) and upgrade the library once an upstream patch is released.

---

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

---

## Security

We take the security of Vatuta seriously. For details on supported versions and instructions on how to privately report
vulnerabilities via GitHub Private Vulnerability Reporting, please consult our [Security Policy](SECURITY.md).
Project security principles, technical boundaries, and cryptographic standards are codified in the
[Vatuta Constitution](.specify/memory/constitution.md).

---

## License

- **Code** is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE).
- **Documentation & content** (docs, diagrams, and original images) are licensed under **CC BY 4.0**.
  See [LICENSE-docs](LICENSE-docs).
- **Third-party materials** (dependencies, icons, fonts) may have their own licenses.
  See [THIRD_PARTY.md](THIRD_PARTY.md).
