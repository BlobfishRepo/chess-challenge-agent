# Repository Safety Rules for Automated Agents

## Never modify ignored files without explicit permission

**Never delete, overwrite, move, rename, truncate, or otherwise modify any file
or directory ignored by `.gitignore` unless the user explicitly requests that
specific operation.** Git does not protect ignored files. They may contain
credentials, local configuration, or important generated data with no
recoverable Git copy. Absence from Git is never evidence that deletion is safe.

- Never delete credentials or secrets during cleanup or refactoring, and never
  print or expose their contents.
- Never treat untracked files as disposable merely because they are uncommitted.
- Inspect `.gitignore` and `git status` before broad filesystem cleanup or deletion.
- Structural refactors must move or edit only the files the refactor requires.
- If an ignored or untracked file seems obsolete and deletion was not explicitly
  requested, leave it alone and mention it to the user.
- Files under `data/` are canonical project data. Do not destructively rewrite
  them during unrelated work.
- Prefer reversible, narrowly scoped changes.
