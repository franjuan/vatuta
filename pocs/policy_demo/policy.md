# Software Change Management & Release Traceability Policy

1. **Active Jira Traceability for Pull Requests**: Every open non-draft pull request in the repository must reference a
   valid Jira issue key from the project (such as `PAY-123`) in its title or description, and that linked Jira issue
   must currently be in `In Progress` or `In Review` status (never `Backlog` or unlinked).
2. **Main Branch Commit Ticket Attribution**: Every non-merge commit on the `main` branch must include a project Jira
   issue key (`<PROJECT>-<number>`) in the first line of its commit message.
3. **Actionable Rollback Plan for High-Priority Changes**: Every open non-draft pull request linked to a `High` or
   `Highest` priority Jira issue must document a concrete, actionable operational rollback or mitigation procedure in
   its pull request description (placeholder notes such as "TBD" or "just revert" do not satisfy this requirement).
4. **Postmortem Documentation on Critical Resolved Bugs**: Every `Bug` issue with `Highest` priority in `Done` status
   must include a `Postmortem:` link or document reference in its Jira description.
