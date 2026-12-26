---
name: vatuta-policy
description: Find, create, and execute local Vatuta policy controls using the shared command-line handlers.
---

# Vatuta policy controls

Run these scripts from the installed Vatuta Poetry environment. Configure the local `policy.controls_directory` and
`policy.evidence_tools` in `config/vatuta.yaml` before using the controls. Configured DSPy compiled prompt artifacts
(`src/policy/compiled/` or `policy.compiled_prompts_dir`) are applied automatically.

- Search controls and inspect their merged parameters:
  `poetry run python skills/vatuta-policy/scripts/query.py --controls-dir data/controls --format json`
- Create controls from a policy file:
  `poetry run python skills/vatuta-policy/scripts/create.py --policy-file policy.md --format json`
- Execute selected controls with explicit parameters:
  `poetry run python skills/vatuta-policy/scripts/execute.py --id 'change-*' --parameters '{"repository":"org/repo"}'`

The scripts accept the same flags as the corresponding `vatuta policy` commands and emit their JSON results and exit
codes. Diagnostics and invocation IDs go to standard error. Set `--controls-dir` or `--output-dir` to choose local
directories when the configured default is not appropriate.
