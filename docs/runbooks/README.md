# Runbooks

Each runbook gives the steps for one task, in order, from the prerequisites to a check that the task worked. The package READMEs, script docstrings and `--help` output are the reference for flags.

## Write a runbook

Use the shape of the existing runbooks:

1. One or two sentences on the outcome, then a table of contents.
2. **Before you start**: everything the reader needs before step 1.
3. Task-named sections with numbered steps, one action per step.
4. A check that the task worked.
5. **When something fails**, as a table of failure and action, where the task has known failures.
6. **Known gaps**, if any.

Add the runbook to this index and to the Documentation table in the root [README](../../README.md#documentation).
