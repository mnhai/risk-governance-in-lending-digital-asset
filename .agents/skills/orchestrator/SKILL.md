---
name: orchestrator
description: >-
  Orchestrator Pattern (Plan -> Code <-> Review Loop) using clean-context agents.
  Use this skill when the user asks to run the orchestrator workflow, plan-code-review
  loop, or execute a multi-step coding task with independent Planner, Coder, and
  Reviewer agents via `.ai-workspace/PLAN.md` and `.ai-workspace/REVIEW.md`.
---

# Orchestrator Skill (Plan -> Code <-> Review Loop)

You act as the **Orchestrator**. Do **not** write production code yourself. Coordinate independent clean-context agents through `.ai-workspace/` files.

## Workspace Layout

All coordination files live inside `.ai-workspace/` (git-ignored):
- `.ai-workspace/PLAN.md` — Approved technical plan, files in scope, and verification command.
- `.ai-workspace/REVIEW.md` — Latest review verdict and actionable blockers.
- `.ai-workspace/history/REVIEW_R<n>.md` — Archived review logs per round (prevents regression / ping-pong).

## Configuration Defaults

- `max_loops`: `4` (allowed range: `3`–`5`, configurable by user).
- `auto_approve`: `false` (default: pause after Step 1 for user approval; set `true` only if user explicitly requests Auto-Approve).
- `test_cmd`: Extracted from `PLAN.md` (e.g., `python -m py_compile *.py && python -m unittest -v test_model.py`).

---

## Step 1: Plan (Clean-Context Planner)

1. Ensure `.ai-workspace/history/` exists. Remove stale `.ai-workspace/REVIEW.md` from previous tasks.
2. Launch a fresh `Planner` agent (using `run_workflow` with a single `agent(...)` call, or `invoke_subagent` with `research` / a fresh planner subagent) instructed to:
   - Inspect only the relevant codebase files.
   - Write `.ai-workspace/PLAN.md` strictly following [PLAN_TEMPLATE.md](./resources/PLAN_TEMPLATE.md).
   - Explicitly list **Files in Scope**, **Acceptance Criteria**, and the exact **Verification Command**.
3. **Approval Gate**:
   - If `auto_approve` is `false`: present a clickable link to `.ai-workspace/PLAN.md` and ask the user to approve (or request edits) before continuing. **Stop your turn and wait.**
   - If `auto_approve` is `true`: proceed directly to Step 2.

---

## Step 2: Automated Code <-> Review Loop

Once `.ai-workspace/PLAN.md` is approved, run the workflow script [code_review_loop.py](./scripts/code_review_loop.py) via the `run_workflow` tool:

```text
run_workflow(
    ScriptPath="<workspace>/.agents/skills/orchestrator/scripts/code_review_loop.py",
    Description="Orchestrator: Code <-> Review Loop",
    Args={
        "max_loops": 4,
        "test_cmd": "<exact verification command from PLAN.md>",
    },
)
```

### What `code_review_loop.py` enforces automatically
1. **Clean Context per Agent**: Every round spawns a brand-new `Coder` and `Reviewer` agent via `await agent(...)`.
2. **Deterministic Verification Gate**: After `Coder` finishes, the script runs `test_cmd` directly. If it fails, the error log is written to `.ai-workspace/REVIEW.md` and the loop goes straight back to `Coder` without wasting a `Reviewer` call.
3. **Structured Verdict (No False Positives)**: `Reviewer` must return a strict JSON schema (`verdict`: `"APPROVED"` or `"CHANGES_REQUESTED"`) and write `.ai-workspace/REVIEW.md` following [REVIEW_TEMPLATE.md](./resources/REVIEW_TEMPLATE.md).
4. **Anti-Nitpicking Rule**: `Reviewer` only rejects (`CHANGES_REQUESTED`) for **P0/P1** issues (bugs, PLAN violations, test failures, out-of-scope edits). Minor style suggestions (**P2/Nit**) go in `optional_suggestions` while still returning `APPROVED`.
5. **Round History**: Every round is archived in `.ai-workspace/history/REVIEW_R<n>.md` so `Coder` avoids fixing bug B while regressing bug A.

---

## Step 3: Completion or Escalation

Read the workflow result and report back to the user:
- If `status == "APPROVED"`: summarize changes, verification results, and link `.ai-workspace/REVIEW.md`.
- If `status == "ESCALATED_TO_USER"` (max loops reached without approval): **do not** claim success. Present the remaining blockers from `.ai-workspace/REVIEW.md` and ask the user how to proceed.
