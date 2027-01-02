# Vatuta - Virtual Assistant for Task Understanding, Tracking & Automation

<div align="center">
  <img src="vatuta.png" alt="Vatuta Logo" width="180"/>

  <p><em>Virtual Assistant for Task Understanding, Tracking &amp; Automation</em></p>

  [![CI](https://github.com/franjuan/vatuta/actions/workflows/ci.yml/badge.svg)](https://github.com/franjuan/vatuta/actions/workflows/ci.yml)
  [![PyPI](https://img.shields.io/pypi/v/vatuta?color=blue)](https://pypi.org/project/vatuta/)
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
engineering managers and simplify project governance and everyday operational follow-up. Distributed
on [PyPI (`vatuta`)](https://pypi.org/project/vatuta/), it runs **both as a standalone CLI client
(`vatuta`) and as a portable Agent Skill (`vatuta-policy`)** that integrates directly into AI coding
and management assistants (Codex, Claude Code, Cursor, Antigravity, Gemini CLI).

Its primary and most mature capability is **Policy Checker** — turning natural-language engineering
policies into reusable, parameter-independent controls verified against live read-only MCP evidence
(GitHub, Jira, Confluence, etc.). Vatuta also includes its original **Knowledge Base & RAG** proof
of concept as an optional extra (`vatuta[rag]`) for cross-source search across Jira, Confluence,
and Slack.

> **Why Vatuta?** Management comes with constant demands for governance, context, and verification.
> Vatuta explores how agentic CLIs and portable skills can automate repetitive compliance checks and
> surface reliable evidence, giving managers more time for people and decisions.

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
- [Installation](#installation)
- [Configuration](#configuration)
- [Integrations](#integrations)
- [Project Structure](#project-structure)
- [Development](#development)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [Security](#security)
- [Release Notes](RELEASE.md)
- [License](#license)

---

## Features

### Policy checking & governance (`vatuta` core)

- 🛡️ **Declarative Policy Controls** — create, query, execute, and audit file-based YAML controls from both the
  `vatuta policy` CLI and the bundled `vatuta-policy` Agent Skill (`vatuta skill install` or `npx skills add`).
- ⚖️ **Dual Evaluation Modes** — deterministic **CEL** expressions for structured assertions and correlated semantic
  **LLM** criteria (`SemanticCriterionSignature`) with JSON Pointer projection and HTML script stripping.
- 🧬 **Validated Authoring & GEPA Optimization** — 11 atomic DSPy signatures with stage-local self-repair,
  full-pipeline `construction_value` parameter-independence leak detection, `--mine-repairs` trajectory mining, and
  offline **GEPA** prompt optimization (`evals/policy/`) so controls remain reusable across teams and repositories.
- 🔌 **Read-Only MCP Evidence Safeguards** — collect live evidence through hardened Docker `stdio` containers or
  pre-running/remote **`streamable_http`** MCP servers (no Docker socket required), enforcing explicit
  `policy.evidence_tools` allowlists, live JSON Schema argument validation, boolean `complete_when` gates, bounded
  JSONata subject selection, and RE2 parameter patterns.
- 🔎 **Diagnostics & Cross-Session Storage** — offline/live readiness checks (`vatuta policy sources`, `doctor`),
  compact/stage/full trace inspection (`vatuta policy trace`), XDG storage defaults (`~/.config/vatuta/`), and strict
  workspace sandboxing (`./.vatuta/`).

### LLM runtime & observability

- 🌐 **Provider-Independent LLM Gateway** — unified **LiteLLM** and **DSPy** abstraction (Google Gemini, Anthropic,
  OpenAI, AWS Bedrock, local models) with selective per-command backend validation (`policy query`, `sources`,
  `doctor`, and `trace` run offline without LLM credentials).
- 📈 **Redacted Traces & Prometheus Telemetry** — persisted policy construction/execution traces
  (`vatuta://traces/policy/...`) and Prometheus metrics across policy signatures, LLM calls, and ingestion/retrieval.

### Knowledge base & RAG (`vatuta[rag]` — optional experimental PoC)

- 📦 **Optional Packaging Extra** — Vatuta's original RAG proof of concept is isolated under `vatuta[rag]` so the core
  CLI and Policy Checker remain fast and lightweight.
- 🎫 **Source Connectors** — incremental checkpointed ingestion for **Jira**, **Confluence**, and **Slack** (plus an
  experimental GitLab PoC and work-in-progress Global Entity Manager).
- 🔍 **Hybrid Vector Retrieval** — dense semantic + BM25 sparse search in Qdrant orchestrated by a LangGraph/DSPy
  agent (`vatuta update`, `vatuta ask`).

### Developer experience

- 🏗️ **Typed & Audited Codebase** — strict `mypy`, Ruff, Black, isort, pydocstyle, Xenon complexity gates, jscpd,
  Bandit, Semgrep, detect-secrets, and `pip-audit` (including PEP 723 script metadata via `scripts/audit_pep723.py`).
- 📦 **Universal Packaging & OIDC Publishing** — PEP 621 `src-layout` wheel bundling `skills/vatuta-policy/` with
  automated PyPI Trusted Publishing (`.github/workflows/release.yml`).
- 📐 **Spec-Kit, Constitution & AI Tooling** — Specification-Driven Development (`specs/`, `.specify/`), formal
  [Project Constitution](.specify/memory/constitution.md) (`v3.0.0`), [Security Policy](SECURITY.md), and
  [RTK](https://github.com/rtk-ai/rtk) CLI token optimization.

---

## Architecture

Vatuta is packaged around a **lightweight core (`vatuta`)** centered on the Policy Checker engine, delivered both as a
CLI and as a portable Agent Skill. Heavy vector/NLP dependencies for the earlier RAG subsystem live in the optional
**`vatuta[rag]`** extra.

| Subsystem | Package Modules | Responsibilities |
| --------- | --------------- | ---------------- |
| **Delivery Interfaces** | `vatuta.client` (`policy`, `skill`, `client`), `skills/vatuta-policy/` | Typer/Rich CLI commands (`vatuta policy`, `vatuta skill`, `vatuta ask/update`) and portable Agent Skill with PEP 723 fallback scripts |
| **Policy Validation Engine (Core)** | `vatuta.policy` (`service`, `creation`, `execution`, `signatures`, `compiled`) | Stateless MCP-ready `PolicyService`, 11-stage DSPy/GEPA authoring, parameter-independence verification, JSONata selection/completeness, CEL + semantic LLM evaluation, and redacted traces |
| **Shared Runtime (Core)** | `vatuta.llm`, `vatuta.mcp`, `vatuta.metrics`, `vatuta.utils` | LiteLLM/DSPy provider manager, MCP Client (`docker_stdio` containers & `streamable_http` endpoints), Prometheus collectors, and XDG / `.vatuta/` path & `0600` `secrets.env` resolution |
| **Knowledge Base & RAG (Optional)** | `vatuta.rag`, `vatuta.sources`, `vatuta.entities` (`vatuta[rag]`) | Experimental ingestion connectors (Jira, Confluence, Slack), Entity Manager, Qdrant hybrid vector index, and LangGraph RAG agent |

Detailed architecture documentation:

- **Policy Checker (Core)**: [Policy Checker Design & ADRs](docs/policy-checker/design.md),
  [DSPy Evaluation & GEPA Optimization](docs/policy-checker/dspy-optimization.md), and
  [Policy Demo Case Study](pocs/policy_demo/dspy-optimization-case-study.md).
- **Knowledge Base & RAG (`vatuta[rag]`)**: [RAG Subsystem Architecture](docs/rag_architecture.md) (component diagram
  and ingestion/storage/query layers).

---

## Tech Stack

| Category | Technology | Role |
| -------- | ---------- | ---- |
| Prompt Engineering | [DSPy](https://github.com/stanfordnlp/dspy) + **GEPA** | Atomic policy signatures, stage-local self-repair, and offline prompt optimization (`evals/policy/`) |
| LLM Abstraction | [LiteLLM](https://litellm.ai/) | Provider-agnostic gateway (Gemini, Claude, GPT, Bedrock, Ollama) |
| Policy DSL & Safety | [JSONata](https://jsonata.org/) (`jsonata-python`), [CEL](https://cel.dev/) (`cel-python`), [jsonschema](https://python-jsonschema.readthedocs.io/), [Google RE2](https://github.com/google/re2) | Evidence completeness/selection, deterministic criteria, live MCP argument validation, and safe regex constraints |
| MCP Integrations | [Model Context Protocol (MCP)](https://modelcontextprotocol.io/), [Docker SDK](https://docker-py.readthedocs.io/), [json-schema-to-pydantic](https://pypi.org/project/json-schema-to-pydantic/) | Read-only evidence and tool execution over hardened `docker_stdio` containers and `streamable_http` servers |
| Agent Skills & Distribution | [Agent Skills](https://agentskills.io/) (`vatuta-policy`), [PyPI (`vatuta`)](https://pypi.org/project/vatuta/), PEP 621 / PEP 723, [uv](https://docs.astral.sh/uv/) / [pipx](https://pipx.pypa.io/) | Bundled portable skill (`vatuta skill install`, `npx skills add`) and standalone CLI packaging |
| CLI & Data Contracts | [Typer](https://typer.tiangolo.com/), [Rich](https://github.com/Textualize/rich), [Pydantic v2](https://docs.pydantic.dev/) | Structured JSON/human CLI UX, strict contracts, and configuration validation |
| Observability | [Prometheus](https://prometheus.io/) + Redacted JSON Traces | Per-signature policy metrics, LLM telemetry, and `vatuta://traces/policy/...` audit artifacts |
| Optional RAG (`vatuta[rag]`) | [LangChain](https://github.com/langchain-ai/langchain), [LangGraph](https://github.com/langchain-ai/langgraph), [Qdrant](https://qdrant.tech/), [Sentence Transformers](https://sbert.net/), [FastEmbed](https://github.com/qdrant/fastembed), [spaCy](https://spacy.io/) | Experimental hybrid search (dense + BM25), chunking, and Jira/Confluence/Slack/GitLab connectors |
| Build & Automation | [Poetry](https://python-poetry.org/), [Just](https://github.com/casey/just), [GitHub Actions](https://github.com/features/actions) | Dependency locking, task runner, CI quality gates, CycloneDX SBOM, and PyPI OIDC Trusted Publishing |
| Quality & Security | [Ruff](https://github.com/astral-sh/ruff), [Black](https://github.com/psf/black), [mypy](https://mypy-lang.org/), [Xenon](https://github.com/rubik/xenon), [Bandit](https://github.com/PyCQA/bandit), [Semgrep](https://semgrep.dev/), [pip-audit](https://github.com/pypa/pip-audit), [detect-secrets](https://github.com/Yelp/detect-secrets), [CodeQL](https://codeql.github.com/) | Formatting, strict typing, complexity/duplication limits, SAST, secret scanning, and Poetry + PEP 723 CVE auditing |
| Spec-Driven & AI Workflow | [Spec-Kit](https://github.com/github/spec-kit), [RTK](https://github.com/rtk-ai/rtk), [Headroom](https://github.com/headroomlabs-ai/headroom) | SDD/BDD specifications (`specs/`, `.specify/`) and CLI/LLM token optimization |

---

## Quick Start

> These steps get Vatuta **running as a user** — either from the standalone `vatuta` CLI or inside an AI assistant
> via the `vatuta-policy` Agent Skill. To contribute or develop from source, see [Installation](#installation).

### Prerequisites

| Requirement | Version / Scope | Notes |
| ----------- | --------------- | ----- |
| [Python](https://www.python.org/) | `>= 3.12, < 3.14` | Tested on 3.12 and 3.13 (3.14 capped while `spaCy` lacks `cp314` wheels for `[rag]`) |
| [uv](https://docs.astral.sh/uv/) or [pipx](https://pipx.pypa.io/) | Recommended | Standalone CLI installation (`uv tool install vatuta`), `uvx`, and PEP 723 skill scripts |
| Read-only MCP servers | Policy evidence | Pre-running `streamable_http` endpoints (no Docker socket needed) or [Docker](https://www.docker.com/) for `docker_stdio` containers |
| LLM API key | Creation / `llm` mode | Gemini, Anthropic, OpenAI, Bedrock, etc. (`query`, `sources`, `doctor`, and `trace` work offline without LLM keys) |
| [Node.js / npx](https://nodejs.org/) | Optional | Only needed if installing the skill with `npx skills add` instead of `vatuta skill install` |
| [Docker](https://www.docker.com/) + Qdrant | Optional (`vatuta[rag]`) | Only required for the experimental RAG knowledge base (see [qdrant_setup.md](docs/qdrant_setup.md)) |

See [Configuration](#configuration) for path resolution, `secrets.env`, and full `vatuta.yaml` examples.

### 1. Policy Checker CLI (Standalone)

Install the lightweight core from [PyPI (`vatuta`)](https://pypi.org/project/vatuta/) and configure your read-only MCP
servers and `policy.evidence_tools` in `~/.config/vatuta/config.yaml` (with secrets in `0600`
`~/.config/vatuta/secrets.env`):

```bash
# Install the lightweight CLI + Policy Checker core
uv tool install vatuta              # or: pipx install vatuta
# Zero-install alternative:
uvx vatuta policy query --help

# 1. Inspect configured MCP evidence sources and verify environment readiness
vatuta policy sources --format json            # offline catalog (--probe for live MCP schemas)
vatuta policy doctor --format json             # offline checks (--live for MCP/LLM handshake)

# 2. Author reusable YAML controls from a Markdown/text policy document
vatuta policy create --policy-file policy.md --policy-id release --format json

# 3. Query local controls (offline; requires no LLM credentials or network access)
vatuta policy query --id 'release-*' --format json

# 4. Execute controls directly or run a guided 2-step natural-language audit
vatuta policy execute --id 'release-*' --parameters '{"repository":"org/repo"}' --format json
vatuta policy check "Check the release controls for org/repo" --format json

# 5. Inspect redacted construction or execution traces
vatuta policy trace <invocation_id> --format json   # compact summary (--stage <name> or --full)
```

Controls and traces use XDG defaults (`~/.local/share/vatuta/controls` and `~/.local/state/vatuta/traces`), stay
isolated inside `./.vatuta/` when a workspace directory exists, and preserve legacy `./data/controls` and
`./logs/policy` paths in repository checkouts (overridable via `--controls-dir`, `--output-dir`, `--trace-dir`, or
`$VATUTA_HOME`). Compiled DSPy prompts load automatically from `src/vatuta/policy/compiled/` (or
`policy.compiled_prompts_dir`).

### 2. `vatuta-policy` Agent Skill (AI Assistants)

Expose Vatuta's policy workflow directly to AI coding and management agents (Codex, Claude Code, Cursor, Antigravity,
Gemini CLI):

```bash
# Option A: Install the skill bundled inside the vatuta CLI wheel
vatuta skill list
vatuta skill install                # installs to ~/.agents/skills/vatuta-policy (--project / --target supported)

# Option B: Install directly from GitHub via the Agent Skills CLI
npx skills add franjuan/vatuta --skill vatuta-policy
```

Once installed, ask your agent in natural language (for example: *"Verify our release governance policy on PR #42 and
explain any violations"*):

- The agent follows the [vatuta-policy SKILL.md playbook](skills/vatuta-policy/SKILL.md) across `sources`, `doctor`,
  `query`, `create`, `execute`, and `trace`.
- Commands run via the `vatuta` CLI when installed, or fall back seamlessly to self-contained PEP 723 `uv run` scripts
  (`skills/vatuta-policy/scripts/*.py`).
- Using `transport: streamable_http` MCP servers lets sandboxed agents execute audits without `/var/run/docker.sock` or
  direct SaaS tokens. See the [Interactive Skill Demo](pocs/policy_demo/skill-demo.md) for recorded walkthroughs.

### 3. Optional Knowledge Base & RAG (`vatuta[rag]`)

> Vatuta's original RAG workflow is less mature than Policy Checker and is distributed as an optional extra.

```bash
# Install with optional RAG & ingestion dependencies
uv tool install "vatuta[rag]"

# Or from a repository checkout (with Poetry >= 2.0, Just, and Docker for local Qdrant):
cp env.example .env
cp config/vatuta.yaml.example config/vatuta.yaml   # configure qdrant: and sources:
just install
just qdrant-start
just load-sources                                  # runs: vatuta update
just assistant "What tickets are blocking the release?" 20
```

---

## Installation

> These steps set up a **full development environment** for contributing to or extending Vatuta.
> If you just want to use Vatuta, follow the [Quick Start](#quick-start) instead.

### Additional prerequisites

On top of Python `>= 3.12, < 3.14`:

| Tool | Version | Notes |
| ---- | ------- | ----- |
| [Poetry](https://python-poetry.org/) | `>= 2.0` | PEP 621 dependency, extras (`--all-extras`), and virtualenv management |
| [Just](https://github.com/casey/just) | any | Developer task runner (`justfile`, plus optional untracked `justfile.local`) |
| [Node.js / npm](https://nodejs.org/) | `>= 20` | Required by `pre-commit` hooks (`markdownlint-cli2` and `jscpd`) |
| [uv](https://docs.astral.sh/uv/) | any | Recommended for testing wheel installs and PEP 723 skill scripts |
| [Docker](https://www.docker.com/) | any | Optional — local Qdrant, `docker_stdio` MCP tests, and `pocs/policy_demo/` |
| [pre-commit](https://pre-commit.com/) | any | Installed via Poetry dev group; required before committing |
| [direnv](https://direnv.net/) | any | Optional — auto-activates the Poetry virtualenv on `cd` |
| [RTK](https://github.com/rtk-ai/rtk) | `>= 0.1` | Optional (Recommended) — CLI proxy reducing AI agent context tokens |

### Development setup

```bash
# 1. Clone the repository
git clone git@github.com:franjuan/vatuta.git
cd vatuta

# 2. (Optional) Auto-activate the Poetry virtualenv when entering the directory
#    Note: .env is already auto-loaded by just — direnv adds shell venv activation
direnv allow

# 3. Copy local configuration templates
cp env.example .env
cp config/vatuta.yaml.example config/vatuta.yaml

# 4. Install all runtime extras (--all-extras), dev tools, and the spaCy NLP model
#    (Tip: use `just dev` for a faster Policy-only setup without downloading the spaCy model)
just setup

# 5. Install pre-commit and commit-msg hooks (enforces linters, security scans, and Signed-off-by DCO)
just pre-commit-install

# 6. Verify linters, type checks, tests, and Poetry + PEP 723 vulnerability audits
just check
just pip-audit

# 7. (Optional) Install and initialize RTK (Rust Token Killer) for AI assistant workflows
curl -fsSL https://raw.githubusercontent.com/rtk-ai/rtk/master/install.sh | sh
rtk init --agent antigravity
```

---

## Configuration

Vatuta resolves configuration, secrets, controls, and traces through `vatuta.utils.paths` across standalone installs,
project workspaces, and repository checkouts:

- **XDG defaults (standalone CLI & Agent Skill)**: `~/.config/vatuta/config.yaml`, optional `0600`
  `~/.config/vatuta/secrets.env`, `~/.local/share/vatuta/controls`, and `~/.local/state/vatuta/traces`.
- **Workspace sandbox (`./.vatuta/`) & environment overrides**: when `./.vatuta/` exists (or `$VATUTA_HOME` is set),
  controls and traces stay isolated inside that directory (`$VATUTA_CONFIG`, `$VATUTA_CONTROLS_DIR`, and
  `$VATUTA_TRACE_DIR` also override individual paths).
- **Repository checkout fallback**: `./config/vatuta.yaml`, `.env`, `./data/controls`, and `./logs/policy`.

### 1. Secrets & environment variables (`secrets.env` / `.env`)

Store credentials in `~/.config/vatuta/secrets.env` (`chmod 600 ~/.config/vatuta/secrets.env`) or copy `env.example` to
`.env` in a repository checkout:

```bash
cp env.example .env
```

| Variable | Scope | Description |
| -------- | ----- | ----------- |
| **Common (LLM, MCP & App)** | | |
| `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `AWS_*` | Common | Provider credentials validated by LiteLLM (`policy query`, `sources`, `doctor`, and `trace` need none) |
| `<SERVER_TOKEN_ENV>` (e.g., `GITHUB_MCP_TOKEN`, `JIRA_API_TOKEN`) | Common (MCP) | Referenced by name via `bearer_token_env`, `headers_from_env`, or `env_passthrough` (never literal secrets in YAML) |
| `VATUTA_HOME`, `VATUTA_CONFIG`, `VATUTA_CONTROLS_DIR`, `VATUTA_TRACE_DIR` | Common | Optional overrides for XDG / workspace config, control, and trace directories |
| `LOG_LEVEL` | Common | Optional log verbosity (default: `INFO`; centralized config in `config/logging.yaml`) |
| **RAG (`vatuta[rag]` optional)** | | |
| `JIRA_USER`, `JIRA_API_TOKEN` | Optional (`[rag]`) | Atlassian account email and API token for direct Jira/Confluence ingestion |
| `SLACK_BOT_TOKEN` | Optional (`[rag]`) | Slack bot token (`xoxb-...`) for Slack ingestion |
| `QDRANT_API_KEY` | Optional (`[rag]`) | Qdrant API key (leave empty for unauthenticated local dev) |

### 2. Application configuration (`config.yaml` / `config/vatuta.yaml`)

Create `~/.config/vatuta/config.yaml` (or `cp config/vatuta.yaml.example config/vatuta.yaml`). The configuration is
organized into **common parameters**, **Policy Checker parameters**, and **optional RAG parameters**:

```yaml
# ─── 1. Common parameters (shared LLM backends & MCP servers) ───

llm_backends:
  gemini_flash:
    model: "gemini/gemini-3.8-flash"
    # temperature is optional and omitted by default; Gemini 3.6+ deprecates sampling temperature
    max_tokens: 800
  gemini_pro:
    model: "gemini/gemini-3.1-pro-preview"
    max_tokens: 2000

mcp_servers:
  # Option A: Pre-running or remote Streamable HTTP server (no Docker socket required by the agent)
  github_http:
    transport: streamable_http
    url: "http://127.0.0.1:8080/mcp"     # https:// required for remote hosts; http:// loopback-only
    bearer_token_env: GITHUB_MCP_TOKEN   # env var name only (never literal secrets)
    allowed_tools:
      - "^search_pull_requests$"
      - "^list_commits$"

  # Option B: Hardened, read-only Docker stdio container
  jira_mcp:
    transport: docker_stdio
    image: "ghcr.io/sooperset/mcp-atlassian"
    auto_pull: true
    allow_network: true
    read_only: true
    env_passthrough:
      - JIRA_URL
      - JIRA_USERNAME
      - JIRA_API_TOKEN
      - READ_ONLY_MODE
    allowed_tools:
      - "^jira_search$"

# ─── 2. Policy Checker parameters (see docs/policy-checker/design.md) ───

policy:
  # controls_directory: null             # ./.vatuta/controls, ./data/controls, or ~/.local/share/vatuta/controls
  # trace_directory: null                # ./.vatuta/traces, ./logs/policy, or ~/.local/state/vatuta/traces
  creation_backend: "gemini_pro"         # llm_backends key for `policy create`
  evaluation_backend: "gemini_flash"     # llm_backends key for `policy check` and `mode: llm` criteria
  trial_attempts: 1                      # live read-only trial attempts during creation (0 = synthetic tests only)
  authoring_max_retries: 2               # stage-local compiler/test self-repair retries per DSPy signature
  discovery_max_queries: 5               # bounded JSONata discovery queries per rule
  discovery_max_output_bytes: 4096       # per-query UTF-8 byte budget (includes [TRUNCATED] marker)
  check_max_filter_queries: 3            # guided `policy check` queries before confirmation
  check_max_output_bytes: 4096           # per-query output budget for guided `policy check`
  redact_prompt_samples: true            # redact prompt/response samples in persisted traces
  # compiled_prompts_dir: null           # override built-in compiled DSPy/GEPA prompt artifacts
  # capture_eval_dir: null               # opt-in directory for sanitized offline evaluation snapshots
  evidence_tools:
    github_http:
      - search_pull_requests
      - list_commits
    jira_mcp:
      - jira_search

# ─── 3. RAG parameters (optional — only required for `vatuta[rag]` commands `update` and `ask`) ───

rag:
  router_backend: "gemini_flash"
  generator_backend: "gemini_pro"

qdrant:
  url: "http://localhost:6333"
  collection_name: "vatuta_documents"
  embeddings_model: "intfloat/multilingual-e5-small"
  embeddings_query_prefix: "query: "
  embeddings_document_prefix: "passage: "
  embeddings_normalize: true
  sparse_embeddings_model: "Qdrant/bm25"

entities_manager:
  storage_path: "data/entities.json"

sources:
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
  slack:
    slack-main:
      enabled: true
      workspace_domain: "https://your-workspace.slack.com"
      channel_types: ["public_channel", "private_channel", "im", "mpim"]
      initial_lookback_days: 30
      channel_window_minutes: 60
      user_cache_path: "data/slack/slack-main/slack_users_cache.json"
      user_cache_ttl_seconds: 604800
      chunk_embedding_model: "intfloat/multilingual-e5-small"
```

See [docs/policy-checker/design.md](docs/policy-checker/design.md) for Policy Checker settings,
[docs/mcp.md](docs/mcp.md) for MCP transport security rules, and [docs/integrations.md](docs/integrations.md) for
optional RAG source parameters.

---

## Integrations

### Model Context Protocol (MCP) — Primary Evidence & Tool Layer

Vatuta includes a security-hardened MCP client used by **Policy Checker** to fetch read-only compliance evidence (for
example from GitHub, Jira, Confluence, or internal governance servers) and by the optional RAG agent for tool calling.
Two transports are supported:

- **Streamable HTTP (`transport: streamable_http`)** — connects to pre-running or remote MCP endpoints (`https://`
  required for remote hosts; `http://` restricted to loopback) using env-var-only token/header references so AI agents
  can run policy audits without `/var/run/docker.sock`.
- **Hardened Docker `stdio` (`transport: docker_stdio`)** — runs isolated containers with read-only root filesystems,
  non-root users, dropped Linux capabilities, optional network isolation, image digest resolution, and explicit
  `env_passthrough`.

Every tool exposed to Policy Checker must match both the server's `allowed_tools` regex patterns and the explicit
`policy.evidence_tools` allowlist. See [docs/mcp.md](docs/mcp.md) for the full security architecture.

### Optional RAG Data Sources & Qdrant (`vatuta[rag]`)

When the `vatuta[rag]` extra is installed, Vatuta can ingest documents into a hybrid Qdrant vector index (dense + BM25
sparse embeddings) with checkpointing, Prometheus metrics, and cross-source [Entity Manager](docs/entity_manager.md)
resolution:

| Integration | Status | Doc |
| ----------- | ------ | --- |
| Jira | ✅ Functional (`[rag]`) | [docs/sources/jira.md](docs/sources/jira.md) |
| Confluence | ✅ Functional (`[rag]`) | [docs/sources/confluence.md](docs/sources/confluence.md) |
| Slack | ✅ Functional (`[rag]`) | [docs/sources/slack.md](docs/sources/slack.md) |
| GitLab | 🧪 PoC (`[rag]`) | — |

Qdrant is **only required for `vatuta[rag]` commands** (`vatuta update`, `vatuta ask`) and can be managed locally via
Docker:

```bash
just qdrant-start      # Start local Qdrant container
just qdrant-status     # Check container status
just qdrant-dashboard  # Open http://localhost:6333/dashboard
just qdrant-stop       # Stop and remove container
```

See [docs/integrations.md](docs/integrations.md) and [docs/qdrant_setup.md](docs/qdrant_setup.md) for setup details.

---

## Project Structure

```text
vatuta/
├── src/
│   └── vatuta/
│       ├── client/          # CLI entry points (vatuta, vatuta policy, vatuta skill)
│       ├── policy/          # Core Policy Checker engine, models/, signatures/, compiled/
│       ├── mcp/             # MCP client runtime (docker_stdio + streamable_http)
│       ├── llm/             # LiteLLM provider abstraction and DSPy LM manager
│       ├── metrics/         # Prometheus telemetry (policy, LLM, ingestion)
│       ├── models/          # Pydantic configuration, source_config, and document schemas
│       ├── utils/           # XDG/workspace paths, logging setup, async bridge, cache
│       ├── rag/             # [rag] Optional RAG engine, LangGraph agent, Qdrant manager
│       ├── sources/         # [rag] Optional connectors (Jira, Confluence, Slack, GitLab)
│       └── entities/        # [rag] Cross-source identity resolution (Entity Manager)
├── skills/
│   └── vatuta-policy/       # Bundled Agent Skill (SKILL.md + PEP 723 scripts/*.py)
├── evals/
│   └── policy/              # Offline DSPy evaluation, leak metrics, repair mining & GEPA
├── specs/                   # Feature specs, contracts, plans, and tasks (e.g., 002-policy-checker/)
├── docs/
│   ├── policy-checker/      # Policy Checker design, glossary, DSPy guide, ADR-001..021
│   ├── sources/             # [rag] Per-source ingestion notes
│   └── rag_architecture.md  # [rag] RAG component diagram and layer overview
├── pocs/
│   └── policy_demo/         # End-to-end governance case study, HTTP MCP runner & skill demo
├── config/                  # vatuta.yaml.example and centralized logging.yaml
├── scripts/                 # CI/dev helpers (audit_pep723.py for PEP 723 pip-audit)
├── tests/                   # Pytest unit & contract test suite (tests/policy/, tests/client/, ...)
├── data/                    # Repo-local storage fallback (controls, Qdrant, caches)
├── logs/                    # Repo-local policy traces and evaluation snapshots
├── .specify/                # Spec-Kit templates, scripts, and memory/constitution.md (v3.0.0)
├── .github/workflows/       # CI, CodeQL, weekly security audit, and PyPI OIDC release.yml
├── pyproject.toml           # PEP 621 metadata, optional [rag] extras, Poetry & tool config
├── poetry.lock              # Locked dependency versions
├── justfile                 # Developer task runner (imports optional justfile.local)
├── .pre-commit-config.yaml  # Formatting, typing, SAST, complexity, docs & DCO hooks
├── .pip-audit-ignore        # Documented temporary CVE/PYSEC exclusions
├── .secrets.baseline        # detect-secrets baseline
├── .markdownlint.json       # Markdown style rules (120-char MD013 limit)
├── .markdownlintignore      # Markdown lint exclusions
├── .envrc                   # direnv virtualenv activation script
├── pyrefly.toml             # Pyrefly LSP configuration
├── env.example              # Environment variables template
├── AGENTS.md                # AI coding assistant instructions and project rules
├── CONTRIBUTING.md          # Contribution workflow and quality requirements
├── RELEASE.md               # Changelog and release notes
├── SECURITY.md              # Vulnerability reporting policy
├── LICENSE                  # Apache License 2.0 (code)
├── LICENSE-docs             # CC BY 4.0 (documentation & diagrams)
├── NOTICE                   # Legal attribution notice
└── THIRD_PARTY.md           # Third-party license attributions
```

---

## Development

### Common commands

`just` automatically loads `.env` (`set dotenv-load`) and imports optional untracked overrides from `justfile.local`:

```bash
# Setup & Environment
just setup                            # Full dev setup (--all-extras + dev tools + spaCy model)
just dev                              # Fast Policy-only dev setup (skips spaCy model download)
just install                          # Runtime dependencies (--all-extras + spaCy model)
just clean                            # Clean up temporary/build/cache files
just reset                            # Full reset (removes Poetry venv + temp files)

# Policy Checker & Skill CLI
just vatuta-help                      # Show vatuta CLI help
poetry run vatuta policy sources      # Inspect configured MCP evidence sources
poetry run vatuta policy doctor       # Run offline readiness checks (--live for MCP/LLM probes)
poetry run vatuta skill list          # List bundled Agent Skills

# Optional RAG (`vatuta[rag]`)
just qdrant-start                     # Start local Qdrant Docker container
just load-sources                     # Ingest data from enabled sources (vatuta update)
just assistant query="..." k="20"     # Query RAG assistant with stats and sources

# Testing, Quality & Security
just check                            # Run lint + format-check + test
just test                             # Run full pytest suite
just test-coverage                    # Run tests with HTML coverage report (--cov=vatuta)
just format                           # Auto-format code (Black + isort + Ruff --fix)
just format-check                     # Check formatting without modifying files
just lint                             # Run Ruff, mypy, pydocstyle, and detect-secrets
just pip-audit                        # Audit Poetry dependencies + PEP 723 inline scripts
just cc                               # Generate Radon cyclomatic complexity & maintainability report
just pre-commit-install               # Install pre-commit and commit-msg (Signed-off-by DCO) hooks
just pre-commit                       # Run all pre-commit hooks across the repository

# Dependency Inspection
just find-dep <pkg>                   # Show package details and reverse dependency tree
just dep-path <pkg> [group]           # Show shortest direct dependency path from pyproject.toml
just --list                           # List all available recipes
```

### Environment management (direnv)

With [direnv](https://direnv.net/) enabled, `.env` and the Poetry virtualenv activate automatically when entering the
repository — no manual `poetry shell` or `source .env` needed:

```bash
direnv allow   # Enable once after cloning
```

### Code quality pipeline

Quality, complexity, documentation, and security gates run automatically via `pre-commit` and GitHub Actions
(`ci.yml`, `codeql.yml`, `weekly.yml`, and `release.yml`):

| Tool | Purpose |
| ---- | ------- |
| **Black** | Python code formatting (120-char line length) |
| **Ruff** | Fast Python linting (E, W, F, I, C, B rules) |
| **isort** | Import ordering (`vatuta`, `evals`, `tests` first-party; `mcp` third-party) |
| **mypy** | Strict static type checking (Python 3.12) |
| **pydocstyle** | Docstring validation (Google convention) |
| **markdownlint-cli2** | Markdown formatting and 120-character line limit (`MD013`) |
| **yamllint** | YAML syntax and style validation |
| **codespell** | Automated spell checking across code and documentation |
| **Bandit** | Python security static analysis (SAST) |
| **Semgrep** | Rule-based SAST scanning |
| **pip-audit** | CVE auditing for locked Poetry packages and PEP 723 scripts (`scripts/audit_pep723.py`) |
| **Radon / Xenon** | Cyclomatic complexity enforcement (max function `D`, module/average `B`) |
| **jscpd** | Copy/paste code duplication detection |
| **detect-secrets** | Secret leak detection against `.secrets.baseline` |
| **Signed-off-by (DCO)** | `commit-msg` hook enforcing `Signed-off-by:` trailers (`git commit -s`) |
| **CodeQL & CycloneDX** | GitHub Advanced Security analysis, SBOM artifacts, and weekly security runs |

### Running tests

```bash
just test tests/policy tests/client/test_policy.py  # Fast Policy Checker & CLI contract suite
just test                                           # Full test suite
just test -v                                        # Verbose output
just test-coverage                                  # Coverage report for `vatuta` (htmlcov/)
```

### Specification-Driven Development (Spec-Kit)

Feature design and delivery follow Specification-Driven Development (SDD / BDD):

- Governance principles, quality gates, and security rules are codified in the
  [Vatuta Constitution](.specify/memory/constitution.md) (`v3.0.0`), alongside templates and helper scripts under
  `.specify/`.
- Feature specifications, contracts, implementation plans, and dependency-ordered task lists live under `specs/` (for
  example, `specs/002-policy-checker/`).
- AI coding agents execute structured SDD phases via Spec-Kit skills (`speckit-specify`, `speckit-clarify`,
  `speckit-plan`, `speckit-tasks`, `speckit-analyze`, `speckit-implement`, `speckit-converge`).

---

## Future Improvements

The current project is a proof of concept. The following areas represent key opportunities for future enhancement,
ordered by cross-cutting security priority, **Policy Checker** evolution, and optional **RAG** backlog:

### Security, privacy & platform maintenance

- **Comprehensive Security Analysis**: Supplement existing static and dependency scans with a thorough evaluation
  against the OWASP Top 10 for LLMs and Generative AI.

- **Personal-Data Protection**: Define and implement detection and redaction of personal data in traces, results, and
  error messages across the project.

- **Upstream Dependency Vulnerability Remediation (`.pip-audit-ignore`)**: Revisit temporary `.pip-audit-ignore`
  exclusions and upgrade as soon as patched upstream releases are published for `diskcache` (`CVE-2025-69872`,
  development-environment impact), `orjson 3.13.0` (`PYSEC-2026-4403`, `PYSEC-2026-4404`, `PYSEC-2026-4405`,
  `PYSEC-2026-4406`), and `pillow 13.0.0` (`CVE-2026-137940`).

- **Testing & Validation**: Expand integration and contract test coverage and strengthen automated validation
  mechanisms across the codebase.

- **Python 3.14 & spaCy Upgrade**: Update the `spacy` dependency constraint in `vatuta[rag]` and uncap Python to
  `<3.15` once `cp314` pre-compiled wheels are published on PyPI.

### Policy Checker roadmap

- **Policy Checker MCP Server Transport (`vatuta policy serve`)**: Expose the stateless, MCP-ready `PolicyService`
  (`create`, `execute`, and `vatuta://traces/policy/...` resource reads) directly over an MCP server transport
  (deferred by design in [ADR-019](docs/policy-checker/adr-019-file-based-policy-operations.md)).

- **Policy DSL Static AST Introspection**: Extend `compile_jsonata` (`src/vatuta/policy/expressions.py`) with static
  AST symbol validation against `jsonata-python`'s live function bindings, root-identifier checks (`allowed_roots`),
  and source-position compiler diagnostics instead of manual prompt warnings.

- **Self-Supervised Compiler Repair Memory**: Automatically persist verified `(attempt_1 failure -> attempt_k pass)`
  compiler repairs across runs without human labels (building on stage-local self-repair and `--mine-repairs`
  trajectory mining in `evals/policy/`).

- **Rich Policy Document Input Formats**: Extract normative policy text from selectable-text PDF and Word (`.docx`)
  documents in addition to Markdown and plain text (deferred in
  [ADR-008](docs/policy-checker/adr-008-policy-input-formats.md)).

- **Bounded Multi-Page & Cross-Tool Evidence Verification**: Support controlled cursor pagination and bounded secondary
  lookups across linked MCP tools (for example, verifying Confluence postmortem content referenced from a Jira ticket —
  [ADR-013](docs/policy-checker/adr-013-independent-evidence-calls.md)).

- **Proactive Policy & Governance Agents**: Evolve from on-demand CLI/skill checks to event-driven or scheduled policy
  audits triggered by repository or issue-tracker events.

### Optional RAG subsystem (`vatuta[rag]`) backlog

- **Automated Prompt Optimization for RAG**: Policy Checker signatures already support offline evaluation and `GEPA`
  optimization in `evals/policy/`; extending the same pipeline to RAG (`src/vatuta/rag/`) remains future work.

- **Entity Manager Overhaul**: Completely review and refactor the cross-source identity resolution architecture
  (`src/vatuta/entities/`).

- **Source Citations**: Enforcing direct linking to original sources in the LLM prompt would improve response
  auditability and reduce hallucinations.

- **Reranking Over Filtering**: Instead of dropping chunks with missing metadata prior to search, implement a reranking
  step to preserve potentially relevant documents in the context.

- **GraphRAG Implementation**: Explore GraphRAG to better handle broad queries, relationships between entities, and
  aggregations that currently overwhelm standard vector RAG.

- **Unsupervised Topic Classification**: Automatically categorize queries and document chunks by topic to enhance
  filtering and reranking accuracy.

- **Real-Time Ingestion**: Transitioning from batch updates to event-driven streaming would enable real-time knowledge
  base updates.

- **Slack Channel Filtering**: Expose the existing internal support for filtering Slack ingestion by specific
  `channel_ids` through application configuration and the CLI.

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
