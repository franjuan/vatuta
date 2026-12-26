#!/usr/bin/env bash
# Source this file (`. pocs/policy_demo/env.sh`) to load `.env` and map its variable names to the ones
# expected by the GitHub and Jira MCP containers. Nothing is printed and `.env` is never modified.
set -a
# shellcheck disable=SC1090
. <(tr -d '\r' < "$(git rev-parse --show-toplevel)/.env")
set +a

export GITHUB_PERSONAL_ACCESS_TOKEN="${GITHUB_ACCESS_TOKEN:?missing GITHUB_ACCESS_TOKEN}"
export GITHUB_READ_ONLY="1"
export JIRA_URL="${JIRA_INSTANCE_URL%/}"
export JIRA_USERNAME="${JIRA_USER:?missing JIRA_USER}"
export READ_ONLY_MODE="true"
