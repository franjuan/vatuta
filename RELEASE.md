# Release Notes

All notable changes to the Vatuta project are documented in this file.

## [0.7.0] - Unreleased

### Added

- **Policy Checker**: Create, query, execute, and check file-based controls via the `vatuta policy` CLI and the
  `vatuta-policy` Agent Skill (`skills/vatuta-policy/`). Built on a stateless `PolicyService` contract with Pydantic v2
  models, atomic YAML persistence without overwrites, `ClientControlQuery` filtering and parameter merging, and a
  guided 2-step `vatuta policy check` flow.
- **Dual Evaluation Modes**: Support deterministic CEL criteria and correlated semantic LLM criteria
  (`SemanticCriterionSignature`) with JSON Pointer projection and HTML script stripping.
- **Policy Diagnostics & Traceability**: Added read-only `vatuta policy trace` (auto-detecting execution/construction
  with compact summary by default, `--stage`, and `--full`), `vatuta policy sources` (offline catalog with opt-in
  `--probe`), and `vatuta policy doctor` (offline readiness checks with opt-in `--live`), plus matching PEP 723 skill
  scripts (`scripts/{trace,sources,doctor}.py`) and a manager-focused `SKILL.md` playbook.
- **Pre-Running / Remote MCP Support (`streamable_http`)**: Added `MCPHttpConfig` (`transport: streamable_http`) with
  HTTPS/loopback safeguards, env-var-only header/token references, and lazy `docker` imports so agents can execute
  policies against already-running MCP servers without `/var/run/docker.sock`.
- **Universal Skill Distribution**: Bundled `skills/vatuta-policy/` inside the wheel, added `vatuta skill list` and
  `vatuta skill install`, updated skill scripts with PEP 723 `vatuta` dependencies, and added automated PyPI
  publishing via `.github/workflows/release.yml` (OIDC Trusted Publishing).
- **End-to-End Control Validation & GEPA Optimization**: Replaced fragile one-shot prompting with a validated,
  self-improving authoring pipeline designed to guarantee **reusable, trustworthy controls** across teams and projects:
  - **Parameter-Independence Verification**: Full-pipeline `construction_value` leak detection and metric penalties
    prevent creation-time sample values from being hardcoded into generated controls across
    `PolicyDecompositionSignature`, `evidence.arguments[*].literal`, `complete_when`, `selection`, and `criterion`
    (`expression`, `condition`, `violation_message`), removing legacy `pocs/policy_demo/controls_by_rule`.
  - **GEPA Prompt Optimization & Repair Mining**: Split authoring into 11 atomic DSPy signatures with embedded JSONata
    reference and `PolicyChatAdapter`, stage-local self-repair (`policy.authoring_max_retries`),
    `PolicyProgramRegistry` (`policy.compiled_prompts_dir`), evaluation snapshots (`policy.capture_eval_dir`),
    `--mine-repairs` trajectory mining, and offline `GEPA` optimization in `evals/policy/` that turns real failures
    into measurable prompt regressions and improvements. Demonstrated in `pocs/policy_demo/` with the optimization
    case study and interactive skill demo (`skill-demo.md`, `simulate_skill_demo.sh`, `mcp_http_servers.sh`,
    `recordings/`).
- **Cross-Session XDG & Workspace Storage**: Added `vatuta.utils.paths` supporting XDG defaults
  (`~/.config/vatuta/`, `~/.local/share/vatuta/controls`, `~/.local/state/vatuta/traces`), strict-workspace
  `./.vatuta/` mode (and `$VATUTA_HOME`), optional `0600` `secrets.env` loading, and backwards-compatible repo-local
  fallback (`./config/vatuta.yaml`, `./data/controls`, `./logs/policy`).
- **Standard Packaging & Lightweight Core**: Migrated to standard `src-layout` (`src/vatuta/...`) with PEP 621
  dependency metadata, splitting heavy RAG/ingestion dependencies into optional `vatuta[rag]` extras while keeping
  core CLI + Policy Checker lightweight (`uv tool install vatuta`, `pipx install vatuta`, `uvx vatuta`).
- **Evidence Safeguards**: Enforce read-only MCP launch safeguards, exact `policy.evidence_tools` allowlisting, live
  JSON Schema argument validation, per-call response caching, strict boolean `complete_when` checks, bounded JSONata
  selection with unique subject identity validation, and RE2 parameter pattern constraints.
- **Diagnostics & Observability**: Persist redacted construction and execution traces (`vatuta://traces/policy/...`)
  recording stage outcomes and `llm_calls` metadata (`call_id`, `prompt_version`, `demo_count`, `validation`), emit
  per-signature Prometheus policy metrics, report structured per-control errors and exit codes, and isolate MCP
  container stderr via `safe_stderr_sink`.
- **Documentation**: Added `docs/policy-checker/` (`design.md`, `glossary.md`, `dspy-optimization.md`, `interview.md`,
  and `adr-001` through `adr-021`) and `docs/rag_architecture.md`, and updated `docs/models.md`,
  `docs/observability.md`, `docs/mcp.md`, `docs/entity_manager.md`, `docs/integrations.md`, `docs/qdrant_setup.md`,
  `CONTRIBUTING.md`, `AGENTS.md`, and `README.md`.

### Changed

- **LLM Provider & Gemini 3.6+ Compatibility**: Made `LLMBackendConfig.temperature` optional (default `None`, omitted
  from requests when unset for Gemini 3.6+ models) in `src/vatuta/models/config.py` and `config/vatuta.yaml.example`,
  and stopped forwarding `role` inside request `metadata` in `LLMProviderManager.get_dspy_lm` because the Gemini API
  rejects it as an unknown field.
- **Top-Level `llm_backends` & Optional RAG Sections**: Promoted `llm_backends` to a shared top-level configuration key
  in `VatutaConfig` (preserving backwards compatibility with legacy `rag.llm_backends`) so `rag:` holds only RAG role
  bindings (`router_backend`, `generator_backend`), made `rag`, `qdrant`, and `sources` optional for policy-only
  setups, and added automatic `name` injection from dictionary keys in `mcp_servers`.
- **Selective Provider Initialization**: Policy commands validate and initialize only the LLM backends needed for the
  requested operation (`creation_backend` / `evaluation_backend`); `policy query` requires no LLM credentials.
- **Policy Configuration**: Added the `policy:` configuration block to `config/vatuta.yaml.example` and
  `src/vatuta/models/config.py` covering storage directories, evidence tools, trial/repair budgets, and prompt
  artifacts.
- **Project Constitution (`v3.0.0`)**: Updated `.specify/memory/constitution.md` to version `3.0.0`.
- **Logging & CI Packaging Updates**: Updated `config/logging.yaml` loggers from `src` to `vatuta` with a dedicated
  `policy_stderr` handler for `vatuta.policy`, updated `justfile` and CI workflows (`ci.yml`, `weekly.yml`) to use
  `poetry install --all-extras` and `--cov=vatuta`, and added PEP 621 dependency parsing to `justfile`.
- **Dependencies**: Updated the locked versions of DSPy to `3.5.1`, LangChain to `1.5.3`, and LangGraph to `1.3.6`;
  raised `typer` to `>=0.34.0,<1.0.0` and moved `pydocstyle` to the `dev` dependency group.

### Removed

- **Legacy `bedrock` CLI Entrypoint**: Removed the `bedrock = "pocs.bedrock_tool:main"` console script from
  `pyproject.toml`.

### Fixed

- **Policy CLI Stdout Isolation**: Updated `setup_logging(policy=True)` in `src/vatuta/utils/logging_config.py` to
  redirect root `RichHandler` and `stdout` `StreamHandler` handlers to `stderr` during policy commands so `--format
  json` output on `stdout` is not polluted by diagnostics.

### Security

- **PEP 723 Script Auditing**: Added `scripts/audit_pep723.py` and integrated it into `just pip-audit`,
  `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, and `.github/workflows/weekly.yml` so external dependencies
  declared in PEP 723 inline script metadata are also audited by `pip-audit`.
- **Audit Ignore List (`.pip-audit-ignore`)**: Removed resolved `CVE-2025-3000` (`torch`) and added temporary
  exclusions for unpatched `orjson 3.13.0` (`PYSEC-2026-4403` through `PYSEC-2026-4406`) and `pillow 13.0.0`
  (`CVE-2026-137940`).
- Updated `transformers` from `5.22.2` to `5.27.1` to address CVE-2026-145808.
- Raised the `fastembed` constraint to `^0.10` and updated `langchain-huggingface` to `1.3.0` and `litellm` to
  `1.115.1` to allow the upgrade to `huggingface-hub` `2.8.0` and Transformers `5.27.1`.

---

## [0.6.0] - 2026-11-08

### Removed

- **Legacy FAISS Backend**: Removed `src.rag.document_manager.DocumentManager` and the direct
  `langchain-community` and `faiss-cpu` dependencies, eliminating the package deprecation warning.
- **Experimental RAG Scripts**: Removed `pocs/rag_poc.py`, `pocs/rag_poc_dspy.py`, and
  `pocs/rag_poc_langgraph_dspy.py`, including their cache-ingestion helpers.
- **Legacy RAG Command**: Removed `pocs.doc_cli rag`. Other commands remain available;
  use `poetry run vatuta ask` for supported RAG queries.

### Changed

- **Qdrant-Only RAG Engine**: Removed legacy manager imports and type annotations. Python integrations should use
  `QdrantDocumentManager(config.qdrant)` instead of the removed FAISS manager constructor.
- **Dependency Cleanup**: Regenerated the Poetry lockfile and removed unused transitive dependencies while preserving
  Qdrant and embedding package versions.

### Tests

- Added regression coverage for existing collection reuse, retriever configuration, missing vector stores,
  graph execution, source-instance filtering, and stable chunk IDs and metadata across repeated ingestion.
- Mocked sparse embeddings in Qdrant unit tests to prevent model downloads and removed FAISS-only tests.
- Verified all 129 tests pass with the `langchain-community` deprecation warning treated as an error.

### Compatibility

- Existing Qdrant collections require no reindexing or data conversion. Qdrant configuration, embedding semantics,
  and persisted data are unchanged. Historical FAISS files are left untouched and are not automatically migrated.
- See [Qdrant compatibility notes](docs/qdrant_setup.md#compatibility-after-faiss-removal) for migration details.

---

## [0.5.2] - 2026-11-08

### Fixed

- **Pre-commit Semgrep Hook**: Forced `EIO_BACKEND=posix` in the Semgrep pre-commit hook configuration to resolve
  runtime I/O backend errors on Linux environments.

### Security

- **Dependencies Update**: Upgraded `fastembed` to `^0.9.1` (`0.9.1`) and `pillow` to `13.0.0`, along with transitive
  dependencies (`mcp`, `langgraph-sdk`, `multidict`, `cryptography`, `aiohttp`), resolving 39 `pip-audit`
  vulnerabilities.

### Documentation

- **README Updates**: Added the Vatuta 0.5.1 project article link and Headroom LLM proxy reference to `README.md`.

---

## [0.5.1] - 2026-09-30

### Fixed

- **CI SBOM Generation**: Granted `contents: write` permission to the SBOM GitHub Actions job to fix failure
  when attaching CycloneDX artifacts to GitHub releases.

### Security

- **Dependencies Update**: Updated `urllib3` to 2.8.0 and `virtualenv` to 21.14.1.

---

## [0.5.0] - 2026-09-28

### Added

- **Provider-Independent LLM Abstraction**: Integrated LiteLLM as the unified language model interface for DSPy
  (`dspy.LM`), decoupling model execution from vendor-specific libraries with dynamic backend instantiation and caching
  via `LLMProviderManager`.
- **Role-Based Model Assignment**: Added independent configuration for query routing (`rag.router_backend`) and
  response synthesis (`rag.generator_backend`), enabling granular optimization of model tier, latency, and cost.
- **Startup Pre-Flight Validation**: Implemented broad, non-intrusive pre-flight validation on startup via
  `validate_backends()` checking model syntax and dynamic environment credential presence via
  `litellm.validate_environment()`, halting cleanly on defects with exit code 1.
- **Prometheus LLM Telemetry**: Added `VatutaMetricsLogger` recording `vatuta_llm_call_latency_seconds`,
  `vatuta_llm_tokens_total`, and `vatuta_llm_calls_total` labeled by `provider`, `role`, `model`, and `status`.
- **Domain LLM Error Hierarchy**: Introduced domain-specific exception hierarchy (`LLMError`, `LLMConfigurationError`,
  `LLMAuthenticationError`, `LLMRateLimitError`, `LLMConnectionError`, `LLMBadRequestError`) in `src/llm/errors.py`.
- **Dedicated Model Documentation**: Created `docs/models.md` detailing provider configuration, role routing, and
  telemetry setup.
- **Security Policy & Vulnerability Reporting**: Introduced `SECURITY.md` establishing supported versions, private
  vulnerability reporting via GitHub Private Vulnerability Reporting, a 7-day initial response SLA, coordinated
  disclosure guidelines, and reference templates.
- **Rust Token Killer (RTK) Integration**: Integrated RTK proxy recommendations and agent behavioral rules into
  `AGENTS.md` and `README.md`, optimizing terminal command execution with 60-90% LLM context token savings.
- **Local Justfile Support (`justfile.local`)**: Added optional local recipe imports (`import? 'justfile.local'`) in
  `justfile` and added `justfile.local` to `.gitignore`. Enables developer-specific recipes and workflow overrides
  without modifying version-controlled configuration.
- **Local AI Agent Workspace Ignores**: Added ignore patterns in `.gitignore` for local AI coding assistant directories
  (`.agents/`, `.claude/`, `.cursor/`, `.gemini/`, `.clinerules/`) to prevent leaking local agent configuration state.

### Changed & Refactored

- **Configuration Schema Migration**: Migrated `config/vatuta.yaml` from legacy `rag.llm_backends` format to
  LiteLLM-native backend schema with strict Pydantic validation (`provider/model_name` syntax, temperature, max tokens).
- **RAG Engine & Agent Integration**: Updated `src/rag/engine.py` and `src/rag/agent.py` to route DSPy contexts
  through `LLMProviderManager.get_dspy_lm(role=...)`.
- **CLI Startup & Runtime Error Handling**: Updated `src/client/client.py` to perform startup pre-flight validation
  and catch runtime `LLMError` failures cleanly with Rich panel output and exit code 1.
- **Agent Behavioral Guidelines (`AGENTS.md`)**: Added RTK command prefix patterns (`rtk git`, `rtk poetry run`) and
  optimization commands (`rtk gain`, `rtk gain --history`).

### Documentation

- **README Security & Tooling Updates**: Updated `README.md` with RTK setup guides, developer workflow prerequisites,
  and links to `SECURITY.md`.

---

## [0.4.0] - 2026-09-17

### Added

- **Spec-Kit & Specification-Driven Development (SDD)**: Integrated Spec-Kit scaffolding, templates (spec, plan,
  tasks, checklist, constitution), CLI scripts (Bash and Python), and workflow registry under `.specify/`. Enables
  rigorous SDD/BDD-style feature planning, specification, and task decomposition.
- **Vatuta Project Constitution**: Codified the project's formal constitution (`.specify/memory/constitution.md`,
  v1.14.0) establishing 11 core principles: Library-First, Clean Architecture, Strict Type Safety, Code Quality &
  Complexity Limits, Centralized Config, Comprehensive Observability, Secret Hygiene & Least Privilege, Test-Driven
  Mocked Boundaries, Documentation as Code, AI Agent Efficiency, and Coordinated Security.
- **Centralized Logging Configuration**: Added versioned `config/logging.yaml` configuring RichHandler with rich
  tracebacks and formatted timestamps, accompanied by `.gitignore` adjustments.

### Changed & Refactored

- **CI/CD & Quality Tooling Exclusions**: Excluded `.specify/` and `.agents/` directories across pre-commit hooks,
  static analysis, secret scanning, and CI pipelines.
- **Agent Behavioral Guidelines (`AGENTS.md`)**: Expanded AI coding assistant instructions with Poetry command
  invocation rules, Spec-Kit workflows, and strict 120-character line length limits.

### Documentation

- **README Architecture & Tooling Updates**: Updated `README.md` with Spec-Kit setup guides and Project
  Constitution governance details.

---

## [0.3.0] - 2026-08-13

### Added

- **Model Context Protocol (MCP) Client Integration**: Enables the `RAGAgent` to dynamically discover, register, and
  invoke external tools provided by MCP servers within the DSPy ReAct routing loop. Input argument schemas are
  generated at runtime directly from server JSON Schema metadata using the `json-schema-to-pydantic` library to
  safely support complex nested structures. Includes end-to-end unit test coverage for container lifecycle and
  tool wrappers.
- **MCP Tool Filtering (Whitelisting)**: Added regex-based tool whitelisting (`allowed_tools`) per MCP server
  configuration, allowing fine-grained restriction of which server tools are exposed to the agent.
- **Hardened Docker Container Execution**: Implemented an isolated stdio container runner for MCP servers using the
  Python Docker SDK. Enforces least-privilege security policies (read-only root filesystem, non-root user execution,
  dropped Linux capabilities, network isolation, resource limits) with pre-run image digest resolution.
- **Sync/Async Execution Bridge**: Introduced a background event loop manager (`AsyncLoopThread`) to safely bridge
  synchronous LangGraph nodes and DSPy ReAct routing loops with asynchronous MCP container stdio sessions without
  blocking or corrupting event loops.
- **MCP Environment Variable Passthrough (`env_passthrough`)**: Added support for forwarding host environment
  variables (such as API tokens from `.env`) securely to MCP Docker containers via `-e VAR_NAME` without exposing
  secrets in YAML files. Supports `${VAR}` expansion in container `args`.
- **MCP Tool Execution Timeout & Exception Protection**: Enforced a 60-second execution timeout on MCP tool calls to
  prevent infinite hangs when external containers encounter network or DNS failures.
- **Agent Lifecycle & CLI Context Management**: Extended `RAGAgent` with context manager support (`__enter__` /
  `__exit__`) for automatic container initialization, dynamic tool discovery, and graceful resource teardown,
  integrated directly into the `vatuta ask` CLI workflow.

### Changed & Refactored

- **Poetry 2.0 Migration & Dependencies**: Upgraded `pyproject.toml` configuration to Poetry 2.0 specification
  standards (`[project]` table format) and added `mcp` (`^1.28.1`) and `docker` (`^7.2.0`) dependencies. Configured
  `isort` and `ruff` (`known_third_party = ["mcp"]`) to prevent import shadowing between PyPI `mcp` and local
  project modules.
- **Logging Hygiene & Architecture**: Replaced ad-hoc `print()` and f-string logging across data sources
  (`slack.py`, `qdrant_manager.py`) with centralized `setup_logging` and lazy string formatting, adhering strictly to
  new code quality guidelines.
- **Python Version Pinning**: Restricted max Python version to `<3.14` in `pyproject.toml` and documentation due to
  compatibility considerations.
- **Default LLM & MCP Image Configurations**: Updated default Gemini LLM model identifier in configuration
  templates to `gemini/gemini-3.7-flash` and updated the default Wikipedia MCP server image reference to
  `mcp/wikipedia-mcp`.
- **Documentation & Operational Troubleshooting**: Added comprehensive MCP architecture and security documentation
  (`docs/mcp.md`), and updated `docs/qdrant_setup.md` with troubleshooting steps for Docker container storage
  permission issues (`data/qdrant` ownership) and API key configuration.

### Fixed

- **Agent Tool Calling Heuristics**: Adjusted DSPy ReAct routing prompt to explicitly emphasize the usage of
  external tools, preventing the LLM from aggressively skipping tool execution when no internal RAG filters were
  needed.

---

## [0.2.1] - 2026-06-13

### Added

- **Embedding Configuration**: Support for configurable embedding prefixes (`embeddings_query_prefix` and
`embeddings_document_prefix`) and L2 normalization (`embeddings_normalize`) in the Qdrant manager.

### Fixed

- **Document Deletion Count**: Fixed a limitation in Qdrant document manager where it would only report up to 10,
000 deleted documents by replacing pagination-based scroll count with native Qdrant `count` API.

---

## [0.2.0] - 2026-06-04

### Added

- **Hybrid Search**: Support for hybrid Qdrant search combining dense embeddings with BM25 sparse vectors.
- **Dynamic Routing**: Implement dynamic routing in RAG and routing summary to outputs, generator input, and client.
- **Multiple Sources**: Allow configuring multiple sources and enable filtering by source type or ID.
- **Configuration & CLI**: Add `--max-tokens` CLI argument to override LLM generation limits.
- **Metrics**: Instrument Jira ingestion with detailed Prometheus metrics.
- **CI/CD & Workflows**: Update weekly/security workflows to generate, parse, and upload JSON pip-audit reports.

### Fixed

- Update search result labeling for hybrid search.

### Changed & Refactored

- Update default embedding model to `multilingual-e5-small` with dynamic max sequence length detection.
- Automatically cap `chunk_max_size_chars` based on embedding model capacity.
- Formalize embedding model configurations and add validation in Qdrant manager.
- Introduce `AgentTool` base class for modular RAG agent tools and simplify agent state management.
- Remove unused chunking parameters from Confluence source.
- Externalize ignored vulnerabilities to `.pip-audit-ignore` and update CI workflows.

---

## [0.1.0] - 2026-04-18

### Added

- **Core Engine**: Initial CLI client, RAG system, and data sources for Slack, Jira, and Confluence.
- **Vector Database**: Integrate Qdrant vector database for RAG with configurations and POCs.
- **LLM Support**: Add Gemini LLM backend support with configurable settings.
- **Chunking Strategy**: Advanced comment chunking (Jira) and structural/semantic chunking (Confluence).
- **Quality & Security**: Integrate SBOM generation, code quality, complexity, and security analysis tools.
- **Repository Setup**: Add Github social preview image and pre-commit Signed-off-by trailer hook.

### Fixed

- Update Qdrant filter key assertion in test from `source` to `metadata.source`.
- Address various mypy type-checking issues.

### Changed & Refactored

- Rename Jira module to `jira_source` and improve content formatting tests.
- Improve type checking by removing mypy ignores and adding pre-commit dependencies.

### Documentation

- Rewrite README with comprehensive architecture, tech stack, quick start guide, and badges.
- Establish licensing, contribution guidelines, and legal notices.
