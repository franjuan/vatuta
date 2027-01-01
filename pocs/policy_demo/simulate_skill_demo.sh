#!/usr/bin/env bash
# Simulate the Vatuta Policy Checker demo using ONLY the vatuta-policy Agent Skill (uv run scripts/*.py)
# against pre-started Streamable HTTP MCP servers, with isolated XDG paths, 6 modular asciinema casts,
# and a live Codex CLI agent session.
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DEMO_ROOT="/tmp/vatuta-skill-demo"
RECORDINGS_DIR="${REPO_ROOT}/pocs/policy_demo/recordings"
RECORD=1
PREPARE_ONLY=0
SKIP_STOP=0
ONLY_SCENE=""
GITHUB_PORT="${VATUTA_DEMO_GITHUB_PORT:-18082}"
JIRA_PORT="${VATUTA_DEMO_JIRA_PORT:-18083}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root)
      DEMO_ROOT="$2"
      shift 2
      ;;
    --recordings-dir)
      RECORDINGS_DIR="$2"
      shift 2
      ;;
    --only)
      ONLY_SCENE="$2"
      shift 2
      ;;
    --no-record)
      RECORD=0
      shift
      ;;
    --prepare-only)
      PREPARE_ONLY=1
      shift
      ;;
    --skip-stop)
      SKIP_STOP=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./pocs/policy_demo/simulate_skill_demo.sh [OPTIONS]

Options:
  --root <dir>            Isolated simulation directory (default: /tmp/vatuta-skill-demo)
  --recordings-dir <dir>  Output directory for asciinema .cast files (default: pocs/policy_demo/recordings)
  --only <1..6|codex>     Run only one scene (1=sources, 2=doctor, 3=create, 4=audit, 5=trace, 6|codex=agent)
  --no-record             Run scenes directly without recording .cast files
  --prepare-only          Bootstrap XDG, wheel, skill files, and HTTP MCP servers without running scenes
  --skip-stop             Keep pre-started HTTP MCP containers running on exit
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

cleanup() {
  if [[ "${SKIP_STOP}" -eq 0 && "${PREPARE_ONLY}" -eq 0 ]]; then
    "${REPO_ROOT}/pocs/policy_demo/mcp_http_servers.sh" stop >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

find_wheel() {
  local wheel
  wheel="$(ls -1t "${REPO_ROOT}"/dist/vatuta-*.whl 2>/dev/null | head -n 1 || true)"
  if [[ -z "${wheel}" ]]; then
    echo "Building local Vatuta wheel..." >&2
    (cd "${REPO_ROOT}" && poetry build -f wheel >/dev/null)
    wheel="$(ls -1t "${REPO_ROOT}"/dist/vatuta-*.whl | head -n 1)"
  fi
  echo "${wheel}"
}

find_codex_bin() {
  if command -v codex >/dev/null 2>&1; then
    command -v codex
    return 0
  fi
  local candidate
  candidate="$(find "${HOME}/.vscode/extensions" "${HOME}/.antigravity/extensions" \
    -maxdepth 5 -name "codex" -type f 2>/dev/null | head -n 1 || true)"
  if [[ -n "${candidate}" ]]; then
    echo "${candidate}"
    return 0
  fi
  return 1
}

extract_skill_from_wheel() {
  local wheel="$1"
  local dest="$2"
  rm -rf "${dest}"
  mkdir -p "${dest}"
  python3 - "${wheel}" "${dest}" <<'PY'
import pathlib, re, stat, sys, zipfile

wheel_path, dest_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
# Before 0.7.0 is published on PyPI, a local pre-release wheel (e.g. 0.7.0rc1) sorts below >=0.7.0 in PEP 440.
# Relax the extracted sandbox copy's PEP 723 floor only when testing a pre-release wheel locally.
match = re.match(r"vatuta-([0-9]+\.[0-9]+\.[0-9]+(?:a|b|rc|dev)[0-9]+)-", wheel_path.name)
prerelease_ver = match.group(1) if match else None
prefix = "vatuta/_bundled_skills/vatuta-policy/"
with zipfile.ZipFile(wheel_path) as zf:
    for info in zf.infolist():
        if not info.filename.startswith(prefix) or info.is_dir():
            continue
        rel = info.filename[len(prefix):]
        target = dest_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        data = zf.read(info.filename)
        if prerelease_ver and rel.startswith("scripts/") and rel.endswith(".py"):
            text = data.decode("utf-8").replace('"vatuta>=0.7.0,<1.0"', f'"vatuta>={prerelease_ver},<1.0"')
            data = text.encode("utf-8")
        target.write_bytes(data)
        if rel.startswith("scripts/") and rel.endswith(".py"):
            target.chmod(target.stat().st_mode | stat.S_IXUSR)
PY
}

write_sandbox_files() {
  local wheel="$1"
  local xdg_root="${DEMO_ROOT}/xdg"
  local cfg_dir="${xdg_root}/config/vatuta"
  local compiled_dir="${cfg_dir}/compiled"
  local ws_onboard="${DEMO_ROOT}/workspace-onboarding"
  local ws_audit="${DEMO_ROOT}/workspace-audit"

  if [[ -z "${ONLY_SCENE}" ]]; then
    rm -rf "${DEMO_ROOT}"
  fi
  mkdir -p "${cfg_dir}" "${compiled_dir}" "${xdg_root}/data" "${xdg_root}/state" \
    "${ws_onboard}" "${ws_audit}" "${DEMO_ROOT}/bin" "${DEMO_ROOT}/scenes"

  cp "${REPO_ROOT}/pocs/policy_demo/compiled/"*.json "${compiled_dir}/"
  cp "${REPO_ROOT}/pocs/policy_demo/policy.md" "${ws_onboard}/policy.md"
  cp "${REPO_ROOT}/config/logging.yaml" "${cfg_dir}/logging.yaml"

  extract_skill_from_wheel "${wheel}" "${ws_onboard}/.agents/skills/vatuta-policy"
  extract_skill_from_wheel "${wheel}" "${ws_audit}/.agents/skills/vatuta-policy"
  extract_skill_from_wheel "${wheel}" "${ws_audit}/.codex/skills/vatuta-policy"

  cat > "${cfg_dir}/config.yaml" <<YAML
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
    url: "http://127.0.0.1:${GITHUB_PORT}/mcp"
    bearer_token_env: "GITHUB_ACCESS_TOKEN"
    timeout_seconds: 60.0
    allowed_tools:
      - "^search_pull_requests$"
      - "^list_commits$"

  jira:
    transport: "streamable_http"
    url: "http://127.0.0.1:${JIRA_PORT}/mcp"
    timeout_seconds: 60.0
    allowed_tools:
      - "^jira_search$"

policy:
  creation_backend: "demo"
  evaluation_backend: "demo"
  compiled_prompts_dir: "${compiled_dir}"
  trial_attempts: 1
  authoring_max_retries: 2
  redact_prompt_samples: false
  evidence_tools:
    github: [search_pull_requests, list_commits]
    jira: [jira_search]
YAML

  # Extract only OPENAI_API_KEY and GITHUB_ACCESS_TOKEN into XDG secrets.env (0600).
  # Jira credentials remain strictly inside the pre-started Jira MCP container.
  python3 - "${REPO_ROOT}/.env" "${cfg_dir}/secrets.env" <<'PY'
import os, pathlib, sys

src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
allowed = {"OPENAI_API_KEY", "GITHUB_ACCESS_TOKEN"}
lines = []
for raw in src.read_text(encoding="utf-8").splitlines():
    stripped = raw.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        continue
    key, value = stripped.split("=", 1)
    key = key.strip()
    if key in allowed:
        lines.append(f"{key}={value.strip()}")
dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
os.chmod(dst, 0o600)
PY

  # Build a minimal PATH directory containing uv/python/coreutils/codex but NEVER vatuta or docker.
  for tool in sh bash env cat ls head tail grep sed awk tr mkdir mktemp cp rm mv touch chmod pwd tee sleep dirname realpath basename readlink python3 uv uvx; do
    local resolved
    resolved="$(command -v "${tool}" || true)"
    if [[ -n "${resolved}" ]]; then
      ln -sf "${resolved}" "${DEMO_ROOT}/bin/${tool}"
    fi
  done
  local codex_bin
  codex_bin="$(find_codex_bin || true)"
  if [[ -n "${codex_bin}" ]]; then
    ln -sf "${codex_bin}" "${DEMO_ROOT}/bin/codex"
  fi
}

write_scene_scripts() {
  local scenes_dir="${DEMO_ROOT}/scenes"
  local ws_onboard="${DEMO_ROOT}/workspace-onboarding"
  local ws_audit="${DEMO_ROOT}/workspace-audit"

  cat > "${scenes_dir}/common.sh" <<'SH'
set -euo pipefail
export TERM=xterm-256color

say() {
  printf '\n\033[1;36m# %s\033[0m\n' "$1"
  sleep 0.5
}

run_cmd() {
  printf '\033[1;32m$ %s\033[0m\n' "$1"
  sleep 0.35
  eval "$1"
  sleep 0.6
}
SH

  cat > "${scenes_dir}/scene1_sources.sh" <<SH
#!/usr/bin/env bash
source "${scenes_dir}/common.sh"
cd "${ws_onboard}"

say "1/3 Verify isolated sandbox (no vatuta CLI on PATH, no Docker socket)"
run_cmd 'command -v vatuta || echo "vatuta binary: not installed (using vatuta-policy skill via uv)"'
run_cmd 'echo "DOCKER_HOST=\$DOCKER_HOST"'

say "2/3 Inspect configured MCP evidence sources offline (sources.py)"
run_cmd 'uv run .agents/skills/vatuta-policy/scripts/sources.py --format text'

say "3/3 Probe live Jira HTTP MCP server & inspect allowed tool schema (--probe --server jira)"
run_cmd 'uv run .agents/skills/vatuta-policy/scripts/sources.py --probe --server jira --format json | python3 -c "import json,sys; d=json.load(sys.stdin); print(json.dumps(d, indent=2)[:1800])"'
: > "${DEMO_ROOT}/scene_ok"
SH

  cat > "${scenes_dir}/scene2_doctor.sh" <<SH
#!/usr/bin/env bash
source "${scenes_dir}/common.sh"
cd "${ws_onboard}"

say "1/3 Simulate permissive secrets.env (0644) and detect issue with doctor.py (offline)"
run_cmd 'chmod 644 "\$XDG_CONFIG_HOME/vatuta/secrets.env"'
run_cmd 'uv run .agents/skills/vatuta-policy/scripts/doctor.py --format text'

say "2/3 Apply doctor remediation (chmod 600 secrets.env)"
run_cmd 'chmod 600 "\$XDG_CONFIG_HOME/vatuta/secrets.env"'

say "3/3 Run full live readiness check: storage, secrets, HTTP MCP & DSPy LMs (--live)"
run_cmd 'uv run .agents/skills/vatuta-policy/scripts/doctor.py --live --format text'
: > "${DEMO_ROOT}/scene_ok"
SH

  cat > "${scenes_dir}/scene3_create.sh" <<SH
#!/usr/bin/env bash
source "${scenes_dir}/common.sh"
cd "${ws_onboard}"

say "1/3 Policy document to onboard (policy.md)"
run_cmd 'cat policy.md'

say "2/3 Author & verify reusable controls via skill script (create.py --trial-attempts 1)"
run_cmd 'uv run .agents/skills/vatuta-policy/scripts/create.py --policy-file policy.md --policy-id change-governance-demo --construction-context "GitHub repository franjuan/vatuta-payments-demo and Jira project PAY." --tag blog-demo --trial-attempts 1 --format json | tee "${DEMO_ROOT}/last-create.json" | python3 -c "import json,sys; d=json.load(sys.stdin); print(json.dumps({\"invocation_id\": d[\"invocation_id\"], \"controls\": [{\"id\": c[\"id\"], \"mode\": c[\"criterion\"][\"mode\"], \"tags\": c[\"tags\"]} for c in d[\"controls\"]], \"errors\": d[\"errors\"]}, indent=2))"'

say "3/3 Generated YAML controls persisted in XDG data directory"
run_cmd 'ls -1 "\$XDG_DATA_HOME/vatuta/controls"'
: > "${DEMO_ROOT}/scene_ok"
SH

  cat > "${scenes_dir}/scene4_audit.sh" <<SH
#!/usr/bin/env bash
source "${scenes_dir}/common.sh"
cd "${ws_audit}"

say "1/3 Switch to a clean audit workspace (no local policy.md or controls/)"
run_cmd 'pwd && ls -la'

say "2/3 Discover controls & merged parameters offline (query.py)"
run_cmd 'uv run .agents/skills/vatuta-policy/scripts/query.py --format json | python3 -c "import json,sys; d=json.load(sys.stdin); print(json.dumps({\"controls\": [{\"id\": c[\"id\"], \"tags\": c[\"tags\"]} for c in d[\"controls\"]], \"merged_parameters\": [p[\"name\"] for p in d[\"merged_parameters\"]]}, indent=2))"'

say "3/3 Execute audit against pre-started HTTP MCP servers (violations + full breakdown)"
run_cmd 'uv run .agents/skills/vatuta-policy/scripts/execute.py --policy-id change-governance-demo --parameters '\''{"github_owner":"franjuan","github_repo":"vatuta-payments-demo","jira_project":"PAY"}'\'' --result-filter violations --format json | python3 -c "import json,sys; d=json.load(sys.stdin); print(json.dumps({\"invocation_id\": d[\"invocation_id\"], \"results\": [{\"control_id\": r[\"control_id\"], \"mode\": r[\"evaluation_mode\"], \"outcome\": r.get(\"outcome\", \"COMPLETED\"), \"findings\": [{\"id\": s[\"descriptive_id\"], \"state\": s[\"state\"], \"reason\": s.get(\"violation_message\")} for s in r[\"subjects\"]]} for r in d[\"results\"]]}, indent=2))"'

run_cmd 'uv run .agents/skills/vatuta-policy/scripts/execute.py --policy-id change-governance-demo --parameters '\''{"github_owner":"franjuan","github_repo":"vatuta-payments-demo","jira_project":"PAY"}'\'' --result-filter all --format json | tee "${DEMO_ROOT}/last-exec.json" | python3 -c "import json,sys; d=json.load(sys.stdin); print(json.dumps({\"invocation_id\": d[\"invocation_id\"], \"summary\": [{r[\"control_id\"]: {\"outcome\": r.get(\"outcome\", \"COMPLETED\"), \"subjects\": [(s[\"descriptive_id\"], s[\"state\"]) for s in r[\"subjects\"]]}} for r in d[\"results\"]]}, indent=2))"'
: > "${DEMO_ROOT}/scene_ok"
SH

  cat > "${scenes_dir}/scene5_trace.sh" <<SH
#!/usr/bin/env bash
source "${scenes_dir}/common.sh"
cd "${ws_audit}"

say "1/3 Compact execution trace summary (trace.py --format text)"
run_cmd 'EXEC_ID=\$(python3 -c "import json; print(json.load(open(\"${DEMO_ROOT}/last-exec.json\"))[\"invocation_id\"])") && uv run .agents/skills/vatuta-policy/scripts/trace.py "\$EXEC_ID" --format text'

say "2/3 Forensic stage inspection: semantic criterion prompt & verdict correlation (--stage criterion)"
run_cmd 'EXEC_ID=\$(python3 -c "import json; print(json.load(open(\"${DEMO_ROOT}/last-exec.json\"))[\"invocation_id\"])") && uv run .agents/skills/vatuta-policy/scripts/trace.py "\$EXEC_ID" --stage criterion --format json | python3 -c "import json,sys; d=json.load(sys.stdin); llm=[s for s in d[\"stages\"] if s.get(\"llm_calls\")]; print(json.dumps(llm, indent=2))"'

say "3/3 Construction trace summary (--operation construction)"
run_cmd 'CREATE_ID=\$(python3 -c "import json; print(json.load(open(\"${DEMO_ROOT}/last-create.json\"))[\"invocation_id\"])") && uv run .agents/skills/vatuta-policy/scripts/trace.py "\$CREATE_ID" --operation construction --format text'
: > "${DEMO_ROOT}/scene_ok"
SH

  cat > "${scenes_dir}/scene6_agent_codex.sh" <<SH
#!/usr/bin/env bash
source "${scenes_dir}/common.sh"
cd "${ws_audit}"

if ! command -v codex >/dev/null 2>&1; then
  echo "Error: codex CLI binary not found on PATH." >&2
  exit 1
fi

say "1/2 Clean workspace with vatuta-policy skill installed for AI coding agents"
run_cmd 'ls -la .agents/skills/vatuta-policy .codex/skills/vatuta-policy'

say "2/2 Live Codex CLI session using vatuta-policy skill (no vatuta CLI, no Docker)"
cat <<'PROMPT'
Prompt -> "Audit whether GitHub repository franjuan/vatuta-payments-demo and Jira project PAY comply with our configured policies. Use the vatuta-policy skill scripts (query -> execute), verify the trace of any LLM-evaluated finding, and summarize prioritized remediations."
PROMPT
sleep 0.6

run_cmd 'codex exec --ephemeral --ignore-user-config --no-read-memories --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox -C "${ws_audit}" "Audit whether GitHub repository franjuan/vatuta-payments-demo and Jira project PAY comply with our configured policies. Follow .agents/skills/vatuta-policy/SKILL.md using uv run .agents/skills/vatuta-policy/scripts/*.py (never vatuta policy check). Run query.py first, then execute.py with --result-filter violations, inspect the execution trace criterion stage with trace.py, and return an executive compliance report with prioritized remediations and the invocation_id."'
: > "${DEMO_ROOT}/scene_ok"
SH

  chmod +x "${scenes_dir}"/*.sh
}

run_scene() {
  local title="$1"
  local script_path="$2"
  local cast_name="$3"

  rm -f "${DEMO_ROOT}/scene_ok"
  echo "=== Running: ${title} ==="
  if [[ "${RECORD}" -eq 1 ]]; then
    mkdir -p "${RECORDINGS_DIR}"
    uvx asciinema rec \
      --overwrite \
      --cols 120 \
      --rows 36 \
      --idle-time-limit 2 \
      --title "${title}" \
      --command "bash ${script_path}" \
      "${RECORDINGS_DIR}/${cast_name}"
  else
    bash "${script_path}"
  fi
  if [[ ! -f "${DEMO_ROOT}/scene_ok" ]]; then
    echo "Error: scene '${title}' failed before completion." >&2
    exit 1
  fi
}

scan_casts_for_secrets() {
  [[ "${RECORD}" -eq 1 ]] || return 0
  python3 - "${RECORDINGS_DIR}" <<'PY'
import pathlib, re, sys

rec_dir = pathlib.Path(sys.argv[1])
pattern = re.compile(r"(sk-proj-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|ATATT[A-Za-z0-9_=-]{20,}|AIza[0-9A-Za-z_-]{30,})")
for cast in sorted(rec_dir.glob("*.cast")):
    text = cast.read_text(encoding="utf-8", errors="ignore")
    if pattern.search(text):
        print(f"ERROR: Potential secret detected in {cast}", file=sys.stderr)
        sys.exit(1)
print("Secret scan clean across all .cast recordings.")
PY
}

should_run() {
  local num="$1"
  local alias="${2:-}"
  [[ -z "${ONLY_SCENE}" || "${ONLY_SCENE}" == "${num}" || ( -n "${alias}" && "${ONLY_SCENE}" == "${alias}" ) ]]
}

main() {
  local wheel
  wheel="$(find_wheel)"
  write_sandbox_files "${wheel}"
  write_scene_scripts

  "${REPO_ROOT}/pocs/policy_demo/mcp_http_servers.sh" start

  # Sandbox environment: isolated XDG, clean PATH (no vatuta/docker), blocked DOCKER_HOST, local wheel via UV_FIND_LINKS.
  export UV_CACHE_DIR="${UV_CACHE_DIR:-${HOME}/.cache/uv}"
  export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${HOME}/.local/share/uv/python}"
  export XDG_CONFIG_HOME="${DEMO_ROOT}/xdg/config"
  export XDG_DATA_HOME="${DEMO_ROOT}/xdg/data"
  export XDG_STATE_HOME="${DEMO_ROOT}/xdg/state"
  export UV_FIND_LINKS="${REPO_ROOT}/dist"
  export UV_PRERELEASE="allow"
  export DOCKER_HOST="unix:///nonexistent/docker.sock"
  export PATH="${DEMO_ROOT}/bin"
  unset VATUTA_CONFIG VATUTA_HOME VATUTA_CONTROLS_DIR VATUTA_TRACE_DIR VATUTA_SECRETS_FILE || true
  unset GITHUB_ACCESS_TOKEN GITHUB_PERSONAL_ACCESS_TOKEN JIRA_API_TOKEN JIRA_USER JIRA_INSTANCE_URL OPENAI_API_KEY || true

  if [[ "${PREPARE_ONLY}" -eq 1 ]]; then
    cat <<EOF
Sandbox ready at: ${DEMO_ROOT}
Export these variables in a shell to interact with the skill manually (no vatuta CLI, no Docker):
  export UV_CACHE_DIR="${UV_CACHE_DIR}"
  export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}"
  export XDG_CONFIG_HOME="${XDG_CONFIG_HOME}"
  export XDG_DATA_HOME="${XDG_DATA_HOME}"
  export XDG_STATE_HOME="${XDG_STATE_HOME}"
  export UV_FIND_LINKS="${UV_FIND_LINKS}"
  export UV_PRERELEASE="allow"
  export DOCKER_HOST="unix:///nonexistent/docker.sock"
  export PATH="${PATH}"
Workspaces:
  Onboarding: ${DEMO_ROOT}/workspace-onboarding
  Audit:      ${DEMO_ROOT}/workspace-audit
EOF
    exit 0
  fi

  # Pre-warm uv PEP 723 environments across both workspaces so cast playback is instant.
  uv cache clean vatuta >/dev/null 2>&1 || true
  for ws in workspace-onboarding workspace-audit; do
    for script in sources doctor create query execute trace; do
      (cd "${DEMO_ROOT}/${ws}" && uv run --reinstall-package vatuta ".agents/skills/vatuta-policy/scripts/${script}.py" --help >/dev/null 2>&1 || true)
    done
  done

  should_run "1" "sources" && run_scene "Vatuta Skill 1: Inspect MCP Evidence Sources (sources.py)" \
    "${DEMO_ROOT}/scenes/scene1_sources.sh" "01-skill-sources.cast"

  should_run "2" "doctor" && run_scene "Vatuta Skill 2: Readiness & Remediation (doctor.py)" \
    "${DEMO_ROOT}/scenes/scene2_doctor.sh" "02-skill-doctor.cast"

  should_run "3" "create" && run_scene "Vatuta Skill 3: Policy Onboarding & Control Creation (create.py)" \
    "${DEMO_ROOT}/scenes/scene3_create.sh" "03-skill-create.cast"

  should_run "4" "audit" && run_scene "Vatuta Skill 4: Cross-Session Audit (query.py -> execute.py)" \
    "${DEMO_ROOT}/scenes/scene4_audit.sh" "04-skill-audit.cast"

  should_run "5" "trace" && run_scene "Vatuta Skill 5: Forensic Trace Inspection (trace.py)" \
    "${DEMO_ROOT}/scenes/scene5_trace.sh" "05-skill-trace.cast"

  should_run "6" "codex" && run_scene "Vatuta Skill 6: Live Codex CLI Agent Using vatuta-policy" \
    "${DEMO_ROOT}/scenes/scene6_agent_codex.sh" "06-agent-codex-skill.cast"

  scan_casts_for_secrets

  echo ""
  echo "Simulation complete!"
  echo "  Controls: ${XDG_DATA_HOME}/vatuta/controls"
  echo "  Traces:   ${XDG_STATE_HOME}/vatuta/traces"
  if [[ "${RECORD}" -eq 1 ]]; then
    echo "  Casts:    ${RECORDINGS_DIR}/"
    ls -lh "${RECORDINGS_DIR}"/*.cast
  fi
}

main
