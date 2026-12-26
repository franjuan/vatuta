# Release review notes

Temporary notes to review before closing this release.

## Evidence profile configuration

- [ ] Review the complexity of `evidence_profiles` in `config/vatuta.yaml.example` from a user's perspective.
- [ ] Understand why `arguments_schema`, `complete_when`, `trace_safe_text_paths`, and `trace_redact_paths` are not
  automatically discovered during source analysis when creating a control.
- [ ] Assess whether source discovery can infer these settings, and identify any that require user input or explicit
  configuration.
