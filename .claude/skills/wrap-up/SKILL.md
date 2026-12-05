---
description: End-of-session log — update STATUS.md, append to LOG.md, propose a commit

disable-model-invocation: true

---

Wrap up this session:

1. Summarise what was done in this session from the conversation and `git diff` / `git status`:
   code or config changes, jobs launched (job ids, configs), results obtained (numbers with
   their run path), decisions made, and anything abandoned and why.
2. Append a dated entry to `docs/LOG.md` (newest at top; 5–15 lines; cite paths, run ids,
   job ids and commit hashes). Create the file if it doesn't exist.
3. Update `docs/STATUS.md` only where the state actually changed (experiment matrix,
   canonical runs, open questions). Don't rewrite unchanged sections.
4. If an `analysis/` output changed, make sure `analysis/README.md` lists how to regenerate it.
5. Show me the diff of the docs, then propose a commit message; commit only after I confirm.