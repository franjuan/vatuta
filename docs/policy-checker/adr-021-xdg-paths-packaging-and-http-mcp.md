# ADR-021: Standard Packaging, XDG & Workspace Paths, and Streamable HTTP MCP

**Date**: 2026-12-30
**Status**: Accepted
**Amends**: [ADR-019](adr-019-file-based-policy-operations.md)

## Context

`ADR-019` decoupled `PolicyService` from file-system storage, leaving configuration, YAML controls, and traces in
repository-relative defaults (`config/vatuta.yaml`, `data/controls`, `logs/policy`) and assuming a Poetry checkout
with Docker `stdio` MCP containers. Distributing Vatuta as a standalone CLI (`uv tool install vatuta`, `pipx`) and
portable Agent Skill (`vatuta-policy`) revealed four practical barriers:

1. Root package `src` was non-distributable on PyPI and eagerly imported heavy RAG/embedding dependencies
   (`sentence-transformers`, `spacy`, `qdrant-client`, `langchain`).
2. Relative working-directory defaults broke cross-session memory across workspaces and created `data/` in arbitrary
   directories.
3. Requiring agents to spawn Docker `stdio` MCP containers forced host agents to access `/var/run/docker.sock` and
   hold upstream SaaS tokens in shell environments.
4. Generated `complete_when` expressions could leak `construction_value` literals (`"PAY"`, `"franjuan"`), preventing
   control reuse across teams.

## Decision

1. **Standard `src-layout` and `[rag]` extra split**:
   - Move all modules under `src/vatuta/` (`packages = [{include = "vatuta", from = "src"}]`).
   - Keep core `vatuta` lightweight (CLI, Policy Checker, DSPy/LiteLLM, MCP runtime) and place heavy RAG/ingestion
     dependencies under optional `vatuta[rag]` with lazy imports in `vatuta.client.client`.
   - Bundle `skills/vatuta-policy/` in the wheel and expose `vatuta skill list` / `vatuta skill install`, while
     keeping PEP 723 skill script dependencies limited solely to `vatuta`.
2. **XDG defaults with workspace sandbox and legacy fallback (`vatuta.utils.paths`)**:
   - Resolve configs, controls, and traces with backwards-compatible precedence:
     - Config: `--config` > `$VATUTA_CONFIG` > `$VATUTA_HOME/config.yaml` > `./config/vatuta.yaml` >
       `$XDG_CONFIG_HOME/vatuta/config.yaml`.
     - Controls: `--controls-dir`/`--output-dir` > `$VATUTA_CONTROLS_DIR` > `$VATUTA_HOME/controls` >
       `./.vatuta/` workspace > `policy.controls_directory` > `./data/controls` > `$XDG_DATA_HOME/vatuta/controls`.
     - Traces: `--trace-dir` > `$VATUTA_TRACE_DIR` > `$VATUTA_HOME/traces` > `./.vatuta/` workspace >
       `policy.trace_directory` > `./logs/policy` > `$XDG_STATE_HOME/vatuta/traces`.
   - **Workspace security boundary**: `.vatuta/config.yaml` may override only `controls_directory` and
     `trace_directory` within the workspace root; privileged fields (`mcp_servers`, `rag`, `sources`, `api_base`,
     `env_passthrough`, `headers_from_env`) are forbidden.
   - Make `qdrant`, `sources`, and `rag` optional on `VatutaConfig` when running non-RAG commands.
   - Fix `policy_scripts.py` to hoist root flags (`--config`, `--log-config`, `--data`, `--verbose`) before `policy`.
3. **Streamable HTTP MCP client (`MCPHttpConfig`)**:
   - Support `transport: streamable_http` in `mcp_servers` alongside `docker_stdio` (default), enforcing `https://`
     for remote endpoints (`http://` permitted on loopback only), env-var-only auth headers (`bearer_token_env`,
     `headers_from_env`), and mandatory `allowed_tools` allowlists in `check_launch_safeguards`.
   - Lazily import `docker` so HTTP-only deployments never require Docker installed or running.
4. **Parameter-agnostic `complete_when`**:
   - Prohibit embedding `construction_value` literals in `complete_when` at both authoring verification
     (`find_hardcoded_construction_values`) and GEPA evaluation (`score_completeness` + counterfactual dataset cases).

## Consequences

- Managers can install `vatuta` and `vatuta-policy` in one line and reuse controls across sessions from any workspace
  (via XDG or strict `./.vatuta/` sandboxes) without cloning the repo or installing PyTorch/Qdrant.
- Agents connecting to pre-running `streamable_http` MCP servers require zero access to `/var/run/docker.sock` or
  upstream SaaS tokens.
- Existing repository checkouts using `./config/vatuta.yaml`, `./data/controls`, `./logs/policy`, and `just install`
  remain backwards compatible.
