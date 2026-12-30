---
name: vatuta-policy
description: >-
  Find, create, and execute Vatuta policy controls to audit engineering governance across repositories, issue
  trackers, and other configured MCP evidence sources.
compatibility: >-
  Requires the `vatuta` CLI (or `uv` for zero-install execution). `query` runs offline; `create` and `execute`
  require network access for LLM providers and configured MCP evidence servers (supports pre-running `streamable_http`
  servers without Docker, or local `docker_stdio` containers).
metadata:
  author: vatuta
  version: "0.7.0"
---

# Vatuta policy controls

Prefer the installed `vatuta` CLI when available on `$PATH`; otherwise use `uvx vatuta` or run the bundled PEP 723
scripts with `uv run`:

- **Search controls and inspect merged parameters** (offline, no LLM or MCP credentials required):
  `vatuta policy query --format json`
  Fallback: `uv run <skill_dir>/scripts/query.py --format json`
- **Create controls from a policy file**:
  `vatuta policy create --policy-file policy.md --format json`
  Fallback: `uv run <skill_dir>/scripts/create.py --policy-file policy.md --format json`
- **Execute selected controls with explicit parameters**:
  `vatuta policy execute --id 'change-*' --parameters '{"repository":"org/repo"}' --format json`
  Fallback: `uv run <skill_dir>/scripts/execute.py --id 'change-*' --parameters '{"repository":"org/repo"}' --format json`

## Storage and configuration resolution

- **Configuration**: Pass `--config <path>`, set `$VATUTA_CONFIG` / `$VATUTA_HOME`, or place config at
  `~/.config/vatuta/config.yaml` (legacy repo-local `./config/vatuta.yaml` is also supported).
- **Cross-session controls and traces**: Defaults to XDG directories (`~/.local/share/vatuta/controls` and
  `~/.local/state/vatuta/traces`), or automatically stays inside `./.vatuta/controls` and `./.vatuta/traces` when a
  `.vatuta/` directory exists in the workspace (useful for workspace-sandboxed agents). Override per call with
  `--controls-dir`, `--output-dir`, or `--trace-dir`.
- **Output contract**: All commands emit a single JSON object on `stdout`, diagnostics and invocation IDs on `stderr`,
  and exit with `0` (clean), `1` (runtime/creation/persistence error), or `2` (invalid input/query/missing parameter).
