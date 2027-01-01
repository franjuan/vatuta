# Policy Checker Demo via Agent Skill (`vatuta-policy`) & Pre-Started HTTP MCP

This guide shows how to run and record the Policy Checker demonstration (**GitHub** `franjuan/vatuta-payments-demo` +
**Jira** `PAY`) **without installing the `vatuta` CLI** and **without giving the AI agent access to Docker**.

Instead of `vatuta policy check`, an AI coding agent equipped with the
[`vatuta-policy` Agent Skill](../../skills/vatuta-policy/SKILL.md) acts as the natural-language planner:

1. **Pre-started MCP servers (`streamable_http`)** run outside the agent sandbox on `127.0.0.1` in read-only mode.
2. **XDG isolation** stores config, controls, and traces outside the workspace (`~/.config/vatuta/`,
   `~/.local/share/vatuta/controls/`, `~/.local/state/vatuta/traces/`), enabling cross-session reuse across separate
   project folders.
3. **PEP 723 skill scripts** (`uv run .../scripts/*.py`) run `sources`, `doctor`, `create`, `query`, `execute`, and
   `trace` directly with `uv`.

---

## Architecture & Security Model

```text
+---------------------------------------------------------------+
| Operator Layer (Docker host, outside agent sandbox)           |
|  - github-mcp-server http  -> 127.0.0.1:18082/mcp (read-only) |
|  - mcp-atlassian http      -> 127.0.0.1:18083/mcp (read-only) |
|    (holds JIRA_URL, JIRA_USERNAME, JIRA_API_TOKEN)            |
+------------------------------^--------------------------------+
                               | HTTP loopback (MCPHttpConfig)
+------------------------------v--------------------------------+
| Agent Sandbox (no `vatuta` on PATH, DOCKER_HOST blocked)      |
|  - Session 1 (workspace-onboarding/): policy.md -> create.py  |
|  - Session 2 (workspace-audit/): query.py -> execute.py       |
|  - XDG config + secrets.env (0600, zero Jira credentials)     |
+---------------------------------------------------------------+
```

Two complementary `MCPHttpConfig` authentication patterns are demonstrated simultaneously:

- **Jira (`mcp-atlassian`)**: Uses server-side operator credentials (`ALLOW_GLOBAL_CRED_FALLBACK=true` on a
  loopback-only container with `--read-only`, `--cap-drop=ALL`, and `--enabled-tools jira_search`). The agent sandbox
  holds **zero Jira tokens**.
- **GitHub (`github-mcp-server http`)**: Uses per-client `Authorization: Bearer` via `bearer_token_env:
  GITHUB_ACCESS_TOKEN` resolved from `secrets.env` (`chmod 600`).

---

## Quick Automated Run + Terminal Recordings (`.cast`)

Ensure `.env` contains `OPENAI_API_KEY`, `GITHUB_ACCESS_TOKEN`, `JIRA_USER`, `JIRA_INSTANCE_URL`, and
`JIRA_API_TOKEN`, and both digest-pinned Docker images have been pulled once (`docker pull ...`).

Build the lightweight wheel and run the full 3-scene simulation + `asciinema` capture:

```bash
poetry build -f wheel
./pocs/policy_demo/simulate_skill_demo.sh
```

This creates an isolated sandbox under `/tmp/vatuta-skill-demo/` (never touching your `~/.config/vatuta` or
`~/.local/share/vatuta`), runs all scenes with `vatuta` absent from `$PATH` and
`DOCKER_HOST=unix:///nonexistent/docker.sock`, scans recordings for accidental secrets, and writes three asciicast v2
files under `pocs/policy_demo/recordings/`:

| Recording | Workspace | Commands |
| --- | --- | --- |
| `01-skill-sources.cast` | `workspace-onboarding/` | `sources.py` (offline) + `sources.py --probe --server jira` |
| `02-skill-doctor.cast` | `workspace-onboarding/` | `doctor.py` (`0644` warning + `chmod 600` fix) + `doctor.py --live` |
| `03-skill-create.cast` | `workspace-onboarding/` | `create.py --trial-attempts 1` (`3` CEL + `1` LLM controls) |
| `04-skill-audit.cast` | `workspace-audit/` | `query.py` -> `execute.py` (`violations` & `all`) |
| `05-skill-trace.cast` | `workspace-audit/` | `trace.py` summary, `--stage criterion`, `--operation construction` |
| `06-agent-codex-skill.cast` | `workspace-audit/` | Live `codex exec` agent (`query` -> `execute` -> `trace`) |

### Useful Runner Flags

- `--only <1..6|codex>`: Re-run and re-record a single scene (for example
  `./pocs/policy_demo/simulate_skill_demo.sh --only codex`).
- `--no-record`: Execute the scenes directly without recording `.cast` files.
- `--prepare-only --skip-stop`: Start the HTTP MCP servers, build the sandbox, and print shell exports so you can record
  an interactive session with your own AI CLI (for example `claude` or `codex`) on top.
- `./pocs/policy_demo/mcp_http_servers.sh {start|status|stop}`: Manage the pre-started HTTP MCP containers manually.

---

## Manual Step-by-Step Replication (For Blog Walkthroughs)

### 1. Start Pre-Running Read-Only HTTP MCP Servers

```bash
./pocs/policy_demo/mcp_http_servers.sh start
```

This starts:

- `vatuta-demo-github-http` on `http://127.0.0.1:18082/mcp` (`--read-only --tools search_pull_requests,list_commits`)
- `vatuta-demo-jira-http` on `http://127.0.0.1:18083/mcp` (`--read-only --enabled-tools jira_search`)

### 2. Bootstrap an Isolated XDG Environment

If testing locally before `vatuta>=0.7.0` is published on PyPI, build the local wheel first and point `uv` to `dist/`:

```bash
poetry build -f wheel
export UV_FIND_LINKS="$(pwd)/dist"
export UV_PRERELEASE="allow"
```

Create an isolated XDG tree (or omit these exports to use `~/.config/vatuta/`, `~/.local/share/vatuta/`, and
`~/.local/state/vatuta/` directly):

```bash
export DEMO_ROOT="/tmp/vatuta-skill-demo"
export XDG_CONFIG_HOME="${DEMO_ROOT}/xdg/config"
export XDG_DATA_HOME="${DEMO_ROOT}/xdg/data"
export XDG_STATE_HOME="${DEMO_ROOT}/xdg/state"
export DOCKER_HOST="unix:///nonexistent/docker.sock"
```

Write `${XDG_CONFIG_HOME}/vatuta/config.yaml` with `streamable_http` MCP entries:

```yaml
rag:
  llm_backends:
    demo:
      model: "openai/gpt-6-luna"
      max_tokens: 32768
  router_backend: "demo"
  generator_backend: "demo"

mcp_servers:
  github:
    transport: "streamable_http"
    url: "http://127.0.0.1:18082/mcp"
    bearer_token_env: "GITHUB_ACCESS_TOKEN"
    timeout_seconds: 60.0
    allowed_tools:
      - "^search_pull_requests$"
      - "^list_commits$"

  jira:
    transport: "streamable_http"
    url: "http://127.0.0.1:18083/mcp"
    timeout_seconds: 60.0
    allowed_tools:
      - "^jira_search$"

policy:
  creation_backend: "demo"
  evaluation_backend: "demo"
  compiled_prompts_dir: "/tmp/vatuta-skill-demo/xdg/config/vatuta/compiled"
  trial_attempts: 1
  authoring_max_retries: 2
  redact_prompt_samples: false
  evidence_tools:
    github: [search_pull_requests, list_commits]
    jira: [jira_search]
```

Copy `pocs/policy_demo/compiled/*.json` into `${XDG_CONFIG_HOME}/vatuta/compiled/`, and place `OPENAI_API_KEY` and
`GITHUB_ACCESS_TOKEN` inside `${XDG_CONFIG_HOME}/vatuta/secrets.env` with `chmod 600`.

### 3. Session 1 — Readiness & Policy Onboarding (`workspace-onboarding/`)

From a workspace containing `policy.md` and `.agents/skills/vatuta-policy/`:

```bash
uv run .agents/skills/vatuta-policy/scripts/sources.py --format text
uv run .agents/skills/vatuta-policy/scripts/doctor.py --live --format text
uv run .agents/skills/vatuta-policy/scripts/create.py \
  --policy-file policy.md \
  --policy-id change-governance-demo \
  --construction-context "GitHub repository franjuan/vatuta-payments-demo and Jira project PAY." \
  --tag blog-demo \
  --trial-attempts 1 \
  --format json
```

All 4 controls (`3` deterministic CEL + `1` semantic LLM) are saved under `$XDG_DATA_HOME/vatuta/controls/`.

### 4. Session 2 — Cross-Session Audit (`workspace-audit/`)

Switch to a separate, empty directory (`workspace-audit/`) where neither `policy.md` nor local `controls/` exists, and
prompt an AI coding agent with `vatuta-policy` installed:

> *"Check whether repository `franjuan/vatuta-payments-demo` and Jira project `PAY` comply with the configured
> policies."*

Following `SKILL.md`, the agent automatically runs two commands:

1. **Discover controls & parameter schema (offline)**:

   ```bash
   uv run .agents/skills/vatuta-policy/scripts/query.py --format json
   ```

2. **Execute audit against pre-started HTTP MCP servers**:

   ```bash
   uv run .agents/skills/vatuta-policy/scripts/execute.py \
     --id 'change-governance-demo-*' \
     --parameters '{"github_owner":"franjuan","github_repo":"vatuta-payments-demo","jira_project":"PAY"}' \
     --result-filter violations \
     --format json
   ```

3. **Full breakdown and trace inspection (optional follow-up)**:

   ```bash
   uv run .agents/skills/vatuta-policy/scripts/execute.py \
     --id 'change-governance-demo-*' \
     --parameters '{"github_owner":"franjuan","github_repo":"vatuta-payments-demo","jira_project":"PAY"}' \
     --result-filter all \
     --format json

   uv run .agents/skills/vatuta-policy/scripts/trace.py <invocation_id> --format text
   ```

### 5. Dedicated Diagnostics & Forensic Trace Commands

The skill also exposes standalone diagnostics and trace inspection without reading raw trace files:

- **Inspect MCP evidence sources & live tool schemas** (`01-skill-sources.cast`):

  ```bash
  uv run .agents/skills/vatuta-policy/scripts/sources.py --format text
  uv run .agents/skills/vatuta-policy/scripts/sources.py --probe --server jira --format json
  ```

- **Diagnose storage, `secrets.env` permissions, and live MCP/LLM readiness** (`02-skill-doctor.cast`):

  ```bash
  uv run .agents/skills/vatuta-policy/scripts/doctor.py --format text
  uv run .agents/skills/vatuta-policy/scripts/doctor.py --live --format text
  ```

- **Inspect execution & construction traces** (`05-skill-trace.cast`):

  ```bash
  uv run .agents/skills/vatuta-policy/scripts/trace.py <exec_invocation_id> --format text
  uv run .agents/skills/vatuta-policy/scripts/trace.py <exec_invocation_id> --stage criterion --format json
  uv run .agents/skills/vatuta-policy/scripts/trace.py <create_invocation_id> --operation construction --format text
  ```

### 6. Using the Skill from an AI Coding Agent (`Codex CLI` & `Antigravity`)

Because `vatuta skill install` follows the standard Agent Skills layout (`.agents/skills/vatuta-policy/` and
`.codex/skills/vatuta-policy/`), any compatible agent can discover and execute the workflow autonomously:

- **Codex CLI (`06-agent-codex-skill.cast`)**:

  ```bash
  codex exec --ephemeral --ignore-user-config --no-read-memories --skip-git-repo-check \
    --dangerously-bypass-approvals-and-sandbox -C /tmp/vatuta-skill-demo/workspace-audit \
    "Audit whether GitHub repository franjuan/vatuta-payments-demo and Jira project PAY comply with our configured \
  policies. Follow .agents/skills/vatuta-policy/SKILL.md using uv run .agents/skills/vatuta-policy/scripts/*.py."
  ```

  Codex reads `SKILL.md`, runs `query.py` -> `execute.py --result-filter violations` -> `trace.py --stage criterion`,
  and returns an executive compliance report with prioritized remediations and the `invocation_id`. For an interactive
  TUI recording, run `./pocs/policy_demo/simulate_skill_demo.sh --prepare-only --skip-stop`, export the printed
  variables, and launch `uvx asciinema rec --cols 120 --rows 36 --idle-time-limit 2 -c codex codex-tui.cast`.

- **Antigravity**: Install the skill in the workspace (`vatuta skill install --project --target agents`, or let
  `simulate_skill_demo.sh --prepare-only --skip-stop` populate `.agents/skills/vatuta-policy/`), open
  `workspace-audit/` in Antigravity with the exported `XDG_*` / `UV_*` environment, and send the same natural-language
  audit prompt. The Antigravity agent follows the exact same `query.py` -> `execute.py` -> `trace.py` playbook.

### 7. Stop Pre-Started Containers

```bash
./pocs/policy_demo/mcp_http_servers.sh stop
```

---

## Replaying & Publishing Terminal Recordings

Play any `.cast` locally in your terminal (press `Space` to pause):

```bash
uvx asciinema play -s 1.5 pocs/policy_demo/recordings/04-skill-audit.cast
uvx asciinema play -s 1.5 pocs/policy_demo/recordings/06-agent-codex-skill.cast
```

For blog publishing:

- **Interactive web player**: Embed [`asciinema-player`](https://docs.asciinema.org/manual/player/quick-start/) pointing
  to the `.cast` file so readers can pause and copy commands/JSON directly.
- **Animated GIF (recommended for WordPress.com Image blocks)**: Convert all `.cast` recordings using
  `ghcr.io/asciinema/agg` without installing anything globally:

  ```bash
  for cast in pocs/policy_demo/recordings/*.cast; do
    name="$(basename "${cast%.cast}")"
    docker run --rm -u 1000:1000 -v "$PWD/pocs/policy_demo/recordings:/data" \
      ghcr.io/asciinema/agg \
      --theme monokai --font-size 14 --speed 1.4 --fps-cap 15 \
      "/data/${name}.cast" "/data/${name}.gif"
  done
  ```

  To convert a GIF to compact H.264 MP4 (`ffmpeg`):

  ```bash
  ffmpeg -i pocs/policy_demo/recordings/06-agent-codex-skill.gif \
    -movflags faststart -pix_fmt yuv420p \
    -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" \
    pocs/policy_demo/recordings/06-agent-codex-skill.mp4
  ```

- **Animated SVG**: Convert with `svg-term` (note that WordPress.com blocks `.svg` uploads by default):
  `npx svg-term-cli --in pocs/policy_demo/recordings/06-agent-codex-skill.cast --out demo.svg --window`.
- **Live AI agent session**: Run `./pocs/policy_demo/simulate_skill_demo.sh --prepare-only --skip-stop`, export the
  printed variables, and record your live coding-agent CLI with:

  ```bash
  uvx asciinema rec --cols 120 --rows 36 --idle-time-limit 2 agent-live.cast
  ```
