#!/usr/bin/env bash
# Manage pre-started, read-only Streamable HTTP MCP containers for the Agent Skill demo.
# Usage: ./pocs/policy_demo/mcp_http_servers.sh {start|stop|status}
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
ENV_FILE="${REPO_ROOT}/.env"

GITHUB_IMAGE="ghcr.io/github/github-mcp-server@sha256:f8ee4dedc7d5c8cb32854ab91cc92a31c55a8a5510708cf8742e9f9427588ca6"
JIRA_IMAGE="ghcr.io/sooperset/mcp-atlassian@sha256:a62b1725c31ef2ac50074eb8b1dac88f9167fa56901b2dfa0a45414225e3431b"

GITHUB_CONTAINER="vatuta-demo-github-http"
JIRA_CONTAINER="vatuta-demo-jira-http"

GITHUB_PORT="${VATUTA_DEMO_GITHUB_PORT:-18082}"
JIRA_PORT="${VATUTA_DEMO_JIRA_PORT:-18083}"

load_env_silently() {
  if [[ ! -f "${ENV_FILE}" ]]; then
    echo "Error: ${ENV_FILE} not found." >&2
    exit 1
  fi
  set -a
  # shellcheck disable=SC1090
  . <(tr -d '\r' < "${ENV_FILE}")
  set +a
}

wait_for_port() {
  local name="$1"
  local port="$2"
  local container="$3"
  local attempt=0
  while (( attempt < 30 )); do
    if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', ${port}), 0.5); s.close()" 2>/dev/null; then
      return 0
    fi
    if ! docker ps --format '{{.Names}}' | grep -qx "${container}"; then
      echo "Error: container '${container}' exited unexpectedly." >&2
      docker logs "${container}" >&2 || true
      exit 1
    fi
    attempt=$((attempt + 1))
    sleep 0.5
  done
  echo "Error: timed out waiting for ${name} MCP server on 127.0.0.1:${port}." >&2
  exit 1
}

start_servers() {
  load_env_silently

  export GITHUB_READ_ONLY="1"
  export JIRA_URL="${JIRA_INSTANCE_URL:?missing JIRA_INSTANCE_URL}"
  export JIRA_URL="${JIRA_URL%/}"
  export JIRA_USERNAME="${JIRA_USER:?missing JIRA_USER}"
  : "${JIRA_API_TOKEN:?missing JIRA_API_TOKEN}"
  export READ_ONLY_MODE="true"
  export ALLOW_GLOBAL_CRED_FALLBACK="true"

  docker rm -f "${GITHUB_CONTAINER}" "${JIRA_CONTAINER}" >/dev/null 2>&1 || true

  # GitHub MCP HTTP server: multi-tenant bearer auth; receives client token via Authorization header.
  docker run -d --rm \
    --name "${GITHUB_CONTAINER}" \
    --read-only \
    --cap-drop=ALL \
    --security-opt=no-new-privileges=true \
    --security-opt=seccomp=builtin \
    --user=1000:1000 \
    --pids-limit=128 \
    --memory=256m \
    --memory-swap=256m \
    --tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m \
    -p "127.0.0.1:${GITHUB_PORT}:8082" \
    -e GITHUB_READ_ONLY \
    "${GITHUB_IMAGE}" \
    http --listen-host 0.0.0.0 --port 8082 --read-only --tools search_pull_requests,list_commits >/dev/null

  # Jira MCP HTTP server: holds operator Jira credentials inside the server boundary; agent holds zero Jira secrets.
  docker run -d --rm \
    --name "${JIRA_CONTAINER}" \
    --read-only \
    --cap-drop=ALL \
    --security-opt=no-new-privileges=true \
    --security-opt=seccomp=builtin \
    --user=1000:1000 \
    --pids-limit=128 \
    --memory=256m \
    --memory-swap=256m \
    --tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m \
    -e HOME=/tmp \
    -p "127.0.0.1:${JIRA_PORT}:8083" \
    -e JIRA_URL \
    -e JIRA_USERNAME \
    -e JIRA_API_TOKEN \
    -e READ_ONLY_MODE \
    -e ALLOW_GLOBAL_CRED_FALLBACK \
    "${JIRA_IMAGE}" \
    --transport streamable-http --host 0.0.0.0 --port 8083 --path /mcp --read-only --enabled-tools jira_search >/dev/null

  wait_for_port "GitHub" "${GITHUB_PORT}" "${GITHUB_CONTAINER}"
  wait_for_port "Jira" "${JIRA_PORT}" "${JIRA_CONTAINER}"

  echo "Started pre-running Streamable HTTP MCP servers:"
  echo "  - github: http://127.0.0.1:${GITHUB_PORT}/mcp (read-only, bearer auth)"
  echo "  - jira:   http://127.0.0.1:${JIRA_PORT}/mcp (read-only, server-held credentials)"
}

stop_servers() {
  docker rm -f "${GITHUB_CONTAINER}" "${JIRA_CONTAINER}" >/dev/null 2>&1 || true
  echo "Stopped Streamable HTTP MCP demo containers."
}

status_servers() {
  for name in "${GITHUB_CONTAINER}" "${JIRA_CONTAINER}"; do
    if docker ps --format '{{.Names}}' | grep -qx "${name}"; then
      echo "${name}: running"
    else
      echo "${name}: stopped"
    fi
  done
}

case "${1:-}" in
  start) start_servers ;;
  stop) stop_servers ;;
  status) status_servers ;;
  *)
    echo "Usage: $0 {start|stop|status}" >&2
    exit 2
    ;;
esac
