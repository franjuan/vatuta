---
name: vatuta-policy
description: >-
  Audit engineering governance across repositories, issue trackers, and other configured MCP evidence sources using
  Vatuta policy controls. Search existing controls, execute compliance audits, inspect available sources, diagnose
  setup issues, review invocation traces, and create new controls from policy documents.
compatibility: >-
  Requires the `vatuta` CLI (or `uv` for zero-install execution). `query`, `trace`, `sources` (without `--probe`),
  and `doctor` (without `--live`) run offline; `create`, `execute`, `sources --probe`, and `doctor --live` require
  network access for LLM providers and configured MCP evidence servers (supports pre-running `streamable_http` servers
  without Docker, or local `docker_stdio` containers).
metadata:
  author: vatuta
  version: "0.7.0"
---

# Vatuta policy controls

Prefer the installed `vatuta` CLI when available on `$PATH`; otherwise use `uvx vatuta` or run the bundled PEP 723
scripts with `uv run`:

- **Search controls and inspect merged parameters** (offline):
  `vatuta policy query --format json`
  Fallback: `uv run <skill_dir>/scripts/query.py --format json`
- **Execute selected controls with explicit parameters**:
  `vatuta policy execute --id 'change-*' --parameters '{"repository":"org/repo"}' --result-filter violations --format json`
  Fallback:
  `uv run <skill_dir>/scripts/execute.py --id 'change-*' --parameters '{"repository":"org/repo"}' --format json`
- **Inspect configured MCP evidence sources** (offline; add `--probe` for live tool schemas):
  `vatuta policy sources --format json`
  Fallback: `uv run <skill_dir>/scripts/sources.py --format json`
- **Run environment & readiness diagnostics** (offline; add `--live` for MCP/LLM handshake):
  `vatuta policy doctor --format json`
  Fallback: `uv run <skill_dir>/scripts/doctor.py --format json`
- **Inspect a sanitized invocation trace** (summary by default; `--stage <name>` or `--full`):
  `vatuta policy trace <invocation_id_or_uri> --format json`
  Fallback: `uv run <skill_dir>/scripts/trace.py <invocation_id_or_uri> --format json`
- **Create controls from a policy document**:
  `vatuta policy create --policy-file policy.md --construction-context "..." --format json`
  Fallback: `uv run <skill_dir>/scripts/create.py --policy-file policy.md --construction-context "..." --format json`

Do **not** invoke `vatuta policy check` from this skill: you already provide natural-language understanding, so call
`query` + `execute` directly to avoid redundant LLM calls.

## When to use this skill

Use this skill for engineering manager and governance requests such as:

- *"Are we ready to release project X?"* / *"Audit PR and Jira hygiene for repo Y."*
- *"Which engineering policies are configured?"* / *"What systems can we audit?"*
- *"Turn this governance document into automated checks."*
- *"Why did the last policy run fail?"* / *"Is Vatuta configured properly?"*

## Manager workflow playbooks

### 1. Running an audit (`query` -> `execute`)

1. Run `query --format json` first (offline) to discover matching controls and their `merged_parameters`.
2. Deduce unambiguous parameter values from the user prompt or workspace context (for example, git remote owner/repo or
   a clearly stated project key) and invoke `execute --result-filter violations --format json` directly.
3. Ask the manager **only** when a required parameter is missing/ambiguous or when multiple unrelated control sets
   match.
4. Use `--result-filter all` only when the manager explicitly asks for the full breakdown including `COMPLIANT` items.

### 2. Creating a new policy (`sources` + `query` -> confirm -> `create`)

1. Run `sources --format json` to confirm the required MCP evidence servers and tools are ready.
2. Run `query --format json` to check for existing `policy_id` values and avoid `CONTROL_FILE_EXISTS` collisions (policy
   update/replacement is not supported in this release).
3. Request a real `--construction-context` trial target (owner/repo, project key, etc.) if the policy needs parameters.
4. **Always confirm** with the manager before invoking `create`: show the proposed `policy_id`, evidence sources, trial
   `construction_context`, and destination controls directory.

### 3. First-run & error recovery (no blind retries)

- **`query` returns `controls: []`**: Run `sources --format json`, summarize which evidence sources are available, and
  offer to create the first policy.
- **Config, credential, LLM, or MCP errors** (`EVIDENCE_UNAVAILABLE`, `EVIDENCE_SERVER_NOT_ALLOWED`, backend errors):
  Run `doctor --format json` and present the exact failing checks and `remediation` steps.
- **`create` or complex evaluation failures**: Run `trace <invocation_id> --format json` (compact summary by default;
  use `--stage <name>` for targeted inspection, and `--full` only if the user explicitly asks for the literal trace).
  Explain the root cause before proposing changes to the policy text or `construction_context`. Never blind-retry
  `create`.

## Executive reporting contract

- Respond in the **same language** as the manager.
- Start with the overall verdict and status counters (`COMPLIANT`, `NON_COMPLIANT`, `NOT_APPLICABLE`, `ERROR`).
- By default, present a prioritized action table containing **only `NON_COMPLIANT` findings**: `descriptive_id`,
  violated control ID, and concrete remediation derived from `violation_message`.
- Explicitly note `NOT_APPLICABLE` controls when zero subjects were in scope.
- Include the `invocation_id` at the bottom for auditability and follow-up `trace` inspection.
- Show `COMPLIANT` items only when the manager explicitly requests the full breakdown.

## Storage, configuration & exit codes

- **Configuration**: Pass `--config <path>`, set `$VATUTA_CONFIG` / `$VATUTA_HOME`, or place config at
  `~/.config/vatuta/config.yaml` (legacy repo-local `./config/vatuta.yaml` is also supported).
- **Cross-session controls and traces**: Defaults to XDG directories (`~/.local/share/vatuta/controls` and
  `~/.local/state/vatuta/traces`), or automatically stays inside `./.vatuta/controls` and `./.vatuta/traces` when a
  `.vatuta/` directory exists in the workspace (useful for workspace-sandboxed agents). Override per call with
  `--controls-dir`, `--output-dir`, or `--trace-dir`.
- **Output contract**: All commands emit a single JSON object on `stdout`, diagnostics and invocation IDs on `stderr`,
  and exit with `0` (clean / degraded warning in `doctor`), `1` (runtime/creation/persistence/missing-trace/doctor
  error), or `2` (invalid input/query/missing parameter).
