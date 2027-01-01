# Policy Checker Demo

Temporary local demo for the blog post. GitHub and Jira are only evidence sources; no demo logic exists in `src/`.
Full design: [demo-plan.md](../../specs/002-policy-checker/demo-plan.md).

## Fixtures

- **GitHub** (public, read-only for others): <https://github.com/franjuan/vatuta-payments-demo>
- **Jira** (`PAY` project on `juanfreecisco.atlassian.net`, statuses as reported by the MCP):

| Key | Type | Priority | Status |
| --- | --- | --- | --- |
| `PAY-1` | Story | Medium | Done |
| `PAY-2` | Story | High | In Review |
| `PAY-3` | Bug | High | Backlog |
| `PAY-4` | Task | Medium | Done |
| `PAY-5` | Story | Low | In Progress |

- **`main` commits**: `PAY-1: ...`, `PAY-4: ...`, `hotfix: bump gateway read timeout to 15s`.
- **Pull requests**: #1 `PAY-2` (concrete rollback plan), #2 `PAY-3` (`TBD` rollback plan), #3 (no Jira key),
  #4 `PAY-5` (draft).

## Credentials

Credentials stay in the git-ignored `.env`: `GITHUB_ACCESS_TOKEN`, `JIRA_USER`, `JIRA_INSTANCE_URL`,
`JIRA_API_TOKEN` and `GEMINI_API_KEY`. Map them to the container variable names without printing them:

```bash
. pocs/policy_demo/env.sh
```

Both MCP servers run read-only (`GITHUB_READ_ONLY=1`, `READ_ONLY_MODE=true`) from digest-pinned images.
Pull them once with `docker pull ghcr.io/github/github-mcp-server` and `docker pull ghcr.io/sooperset/mcp-atlassian`,
and keep the digests in `vatuta.demo.yaml` aligned with `docker image ls --digests`.

## Expected verdicts

| Rule | Mode | Result (`--result-filter all`) |
| --- | --- | --- |
| `pr-jira-traceability` | deterministic | PR #1 `COMPLIANT`; PR #2, #3 `NON_COMPLIANT` (PR #4 draft excluded) |
| `commit-ticket-prefix` | deterministic | `PAY-1`, `PAY-4` `COMPLIANT`; `hotfix` `NON_COMPLIANT` |
| `high-priority-rollback-plan` | llm | PR #1 `COMPLIANT`; PR #2 `NON_COMPLIANT` |
| `critical-incident-postmortem-link` | deterministic | `NOT_APPLICABLE` |

## Capture steps

Run from the repository root after `. pocs/policy_demo/env.sh`.

1. **Context**: screenshot the Jira `PAY` board next to the GitHub pull request list and `main` history.
2. **Create controls**:

   ```bash
   poetry run vatuta --config pocs/policy_demo/vatuta.demo.yaml policy create \
     --policy-file pocs/policy_demo/policy.md --policy-id change-governance-demo \
     --construction-context "GitHub repository franjuan/vatuta-payments-demo and Jira project PAY." \
     --tag blog-demo --trial-attempts 1
   ```

3. **Generated control**: show one YAML file from `pocs/policy_demo/controls/`.
4. **Check**:

   ```bash
   poetry run vatuta --config pocs/policy_demo/vatuta.demo.yaml policy check \
     "Check change-governance compliance for GitHub repo franjuan/vatuta-payments-demo and Jira project PAY"
   ```

5. **Full audit**:

   ```bash
   poetry run vatuta --config pocs/policy_demo/vatuta.demo.yaml policy execute \
     --policy-id change-governance-demo --result-filter all \
     --parameters '{"github_owner":"franjuan","github_repo":"vatuta-payments-demo","jira_project":"PAY"}'
   ```

   Both CLI subcommands and the Agent Skill wrapper scripts (`skills/vatuta-policy/scripts/*.py`) accept `--config`.

6. **Diagnostics & Trace**:

   ```bash
   poetry run vatuta --config pocs/policy_demo/vatuta.demo.yaml policy sources --format text
   poetry run vatuta --config pocs/policy_demo/vatuta.demo.yaml policy doctor --format text
   poetry run vatuta --config pocs/policy_demo/vatuta.demo.yaml policy trace <invocation_id> --format text
   ```

   Raw trace artifacts are written under `logs/policy_demo/{execution|construction}/<invocation_id>/`.

Jira `jira_search` returns `total: -1`, so completeness rules rely on `$count(issues) < limit` for that call.

## Agent Skill & Pre-Started HTTP MCP Simulation

To run and record the same demo **without the `vatuta` CLI** (using `uv run` on the `vatuta-policy` PEP 723 scripts
against pre-started `streamable_http` MCP containers and isolated XDG paths), follow [skill-demo.md](skill-demo.md)
or run:

```bash
poetry build -f wheel
./pocs/policy_demo/simulate_skill_demo.sh
```

This records 6 modular asciicast v2 terminal demos under `pocs/policy_demo/recordings/` (`sources`, `doctor`,
`create`, `audit`, `trace`, and a live `Codex CLI` agent session) using [mcp_http_servers.sh](mcp_http_servers.sh)
and [simulate_skill_demo.sh](simulate_skill_demo.sh).
