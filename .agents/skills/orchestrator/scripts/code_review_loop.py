"""Orchestrator Phase 2: Automated Coder -> Test Gate -> Reviewer Loop.

Executed via Antigravity's `run_workflow` tool.
Each round spawns fresh clean-context Coder and Reviewer agents, runs a
deterministic test/compile gate before calling Reviewer, enforces structured
JSON verdicts (preventing keyword false positives), and archives each round.

Expected `args` dict:
  - max_loops (int, optional): 1..5, default 4
  - test_cmd (str, optional): shell command to verify build/tests after Coder
  - model (str, optional): model tier for agents ("inherit", "flash", "pro")
"""

import json
import subprocess
from pathlib import Path

workspace = Path(WORKSPACES[0]) if WORKSPACES else Path.cwd()
ai_dir = workspace / ".ai-workspace"
history_dir = ai_dir / "history"
history_dir.mkdir(parents=True, exist_ok=True)

plan_path = ai_dir / "PLAN.md"
review_path = ai_dir / "REVIEW.md"

if not plan_path.exists():
    raise FileNotFoundError(
        f"Missing {plan_path}. Run Step 1 (Planner) to create .ai-workspace/PLAN.md first."
    )

max_loops = int(args.get("max_loops", 4)) if "args" in globals() and args else 4
max_loops = max(1, min(max_loops, 5))
test_cmd = (args.get("test_cmd") or "").strip() if "args" in globals() and args else ""
agent_model = (args.get("model") or "inherit") if "args" in globals() and args else "inherit"

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["APPROVED", "CHANGES_REQUESTED"],
        },
        "blockers": {
            "type": "array",
            "items": {"type": "string"},
            "description": "P0/P1 issues that MUST be fixed (bugs, PLAN violations, test failures, out-of-scope edits).",
        },
        "optional_suggestions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "P2/Nit suggestions that do NOT block approval.",
        },
        "summary": {"type": "string"},
    },
    "required": ["verdict", "blockers", "optional_suggestions", "summary"],
}


def run_test_gate(cmd: str) -> tuple[bool, str]:
    """Run deterministic compile/test command before invoking Reviewer."""
    if not cmd:
        return True, "No test_cmd configured; skipped automated gate."
    proc = subprocess.run(
        cmd,
        shell=True,
        cwd=str(workspace),
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    output = output.strip()
    if len(output) > 8000:
        output = output[:3000] + "\n...[truncated]...\n" + output[-4500:]
    return proc.returncode == 0, output


def write_review_markdown(
    round_idx: int,
    verdict: str,
    source: str,
    summary: str,
    blockers: list[str],
    optional_suggestions: list[str],
    gate_output: str = "",
) -> None:
    lines = [
        f"VERDICT: {verdict}",
        f"ROUND: {round_idx}",
        f"SOURCE: {source}",
        "",
        "## Summary",
        summary,
        "",
        "## Blockers (P0/P1 — Must Fix)",
    ]
    if blockers:
        lines.extend(f"- {b}" for b in blockers)
    else:
        lines.append("- None")

    lines.extend(["", "## Optional Suggestions (P2/Nit — Non-Blocking)"])
    if optional_suggestions:
        lines.extend(f"- {s}" for s in optional_suggestions)
    else:
        lines.append("- None")

    if gate_output:
        lines.extend(["", "## Automated Gate Output", "```text", gate_output, "```"])

    content = "\n".join(lines) + "\n"
    review_path.write_text(content, encoding="utf-8")
    (history_dir / f"REVIEW_R{round_idx}.md").write_text(content, encoding="utf-8")


final_status = "ESCALATED_TO_USER"
last_review = {}

for round_idx in range(1, max_loops + 1):
    # ------------------------------------------------------------------
    # 1. CODER (Fresh Clean Context)
    # ------------------------------------------------------------------
    phase(f"Round {round_idx}/{max_loops} — Coder")
    has_prior_review = review_path.exists()
    coder_prompt = (
        f"You are the Coder Agent (Round {round_idx}/{max_loops}) with a clean context.\n"
        f"Workspace: {workspace}\n\n"
        "Instructions:\n"
        "1. Read `.ai-workspace/PLAN.md` completely.\n"
        + (
            "2. Read `.ai-workspace/REVIEW.md` and check `.ai-workspace/history/` to fix EVERY P0/P1 blocker without regressing previously fixed items.\n"
            if has_prior_review
            else "2. Implement all requirements in `.ai-workspace/PLAN.md`.\n"
        )
        + "3. ONLY modify files listed under 'Files in Scope' in `PLAN.md`.\n"
        + (
            f"4. Before finishing, run `{test_cmd}` and verify it passes.\n"
            if test_cmd
            else "4. Run syntax/unit checks before finishing.\n"
        )
        + "5. Call `finish` with a concise list of modified files and what you changed."
    )
    coder_summary = await agent(
        coder_prompt,
        role=f"Coder R{round_idx}",
        model=agent_model,
        schema={"type": "string"},
    )
    log(f"[Round {round_idx}] Coder done: {coder_summary[:200]}")

    # ------------------------------------------------------------------
    # 2. DETERMINISTIC TEST GATE
    # ------------------------------------------------------------------
    phase(f"Round {round_idx}/{max_loops} — Test Gate")
    gate_ok, gate_out = run_test_gate(test_cmd)
    if not gate_ok:
        log(f"[Round {round_idx}] Test Gate FAILED — returning to Coder (skipping Reviewer).")
        write_review_markdown(
            round_idx=round_idx,
            verdict="CHANGES_REQUESTED",
            source="AUTOMATED_TEST_GATE",
            summary=f"Verification command `{test_cmd}` failed. Fix before LLM review.",
            blockers=[f"Command `{test_cmd}` exited with non-zero status. See gate output below."],
            optional_suggestions=[],
            gate_output=gate_out,
        )
        last_review = {
            "verdict": "CHANGES_REQUESTED",
            "blockers": [f"Automated test gate `{test_cmd}` failed."],
            "optional_suggestions": [],
            "summary": "Failed deterministic test gate.",
        }
        continue
    log(f"[Round {round_idx}] Test Gate PASSED.")

    # ------------------------------------------------------------------
    # 3. REVIEWER (Independent Fresh Clean Context)
    # ------------------------------------------------------------------
    phase(f"Round {round_idx}/{max_loops} — Reviewer")
    reviewer_prompt = (
        f"You are the independent Reviewer Agent (Round {round_idx}/{max_loops}) with a clean context.\n"
        f"Workspace: {workspace}\n\n"
        "Instructions:\n"
        "1. Read `.ai-workspace/PLAN.md` and inspect the actual modified code files.\n"
        "2. If `.ai-workspace/history/` contains prior reviews, verify that all prior blockers are resolved and no regressions were introduced.\n"
        f"3. Automated verification gate (`{test_cmd or 'none'}`) already PASSED.\n"
        "4. Classify findings strictly:\n"
        "   - P0/P1 (blockers): bugs, wrong math/logic, missing PLAN acceptance criteria, broken error handling, or edits outside 'Files in Scope'.\n"
        "   - P2/Nit (optional_suggestions): style, naming, minor refactoring.\n"
        "5. Anti-nitpicking rule: ONLY return `CHANGES_REQUESTED` if `blockers` is non-empty. "
        "If only P2/Nit items exist, return `APPROVED` and list them in `optional_suggestions`.\n"
        "6. Call `finish` with the required JSON object."
    )
    review = await agent(
        reviewer_prompt,
        role=f"Reviewer R{round_idx}",
        model=agent_model,
        schema=REVIEW_SCHEMA,
    )
    last_review = review

    # Enforce consistency: empty blockers cannot reject, non-empty blockers cannot approve
    verdict = review["verdict"]
    if verdict == "APPROVED" and review["blockers"]:
        verdict = "CHANGES_REQUESTED"
    elif verdict == "CHANGES_REQUESTED" and not review["blockers"]:
        verdict = "APPROVED"

    write_review_markdown(
        round_idx=round_idx,
        verdict=verdict,
        source="REVIEWER_AGENT",
        summary=review["summary"],
        blockers=review["blockers"],
        optional_suggestions=review["optional_suggestions"],
        gate_output=gate_out if test_cmd else "",
    )
    log(
        f"[Round {round_idx}] Reviewer verdict: {verdict} "
        f"(blockers={len(review['blockers'])}, nits={len(review['optional_suggestions'])})"
    )

    if verdict == "APPROVED":
        final_status = "APPROVED"
        break

result = {
    "status": final_status,
    "rounds_used": round_idx,
    "max_loops": max_loops,
    "review_file": str(review_path),
    "last_review": last_review,
}
print(json.dumps(result, ensure_ascii=False, indent=2))
