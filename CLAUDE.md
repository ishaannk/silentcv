# silentcv: working rules

An open-source benchmark of computer vision pipelines that fail silently: the code runs, but accuracy
is wrong. Two tracks: **Diagnose** (name bug class, file and line as JSON) and **Repair** (an agent
fixes the pipeline, a hidden test checks accuracy). Later we fine-tune a small model on Diagnose.

Read `PLAN.md` first: phase status, decisions, next step. `PROMPT.md` (local only, not in git) has the
full brief and wins over this summary.

## Commands

- Install: `uv sync`
- Fast tests: `uv run pytest -m "not docker"`
- All tests (needs Docker): `uv run pytest`
- Lint a task: `uv run harbor lint --extend-select unpinned-image tasks/<name>`
- Check all tasks against the oracle and the cheats: `uv run python scripts/check_tasks.py`
- Prove that every bug of a task matters: see the top of `scripts/leave_one_bug_in.py`
- Website: `uv run python scripts/site_data.py`, then `npm ci && npm run dev` in `site/`
- Run a task: `uv run harbor run -p tasks/<name> -a oracle`
- Submit a Kaggle job (commit and push first): `uv run python kaggle/submit.py repair 11 qwen35b-1`
- On Windows set `PYTHONUTF8=1` before calling Harbor directly.

## Constraints

- Budget is $0. No payment card, paid credits or trials that start billing. If blocked, offer a free way.
- Windows 11 laptop, no NVIDIA GPU, little free disk. Ask before anything uses more than 5 GB.
- Tasks run on CPU with no network. The verifier finishes in under 60 s. Data is small, synthetic, seeded.
- Hidden tests never enter the agent's workspace. Use Harbor's separate verifier.
- Kaggle has no Docker: the agent loop needs a Docker backend and a subprocess backend that agree.
- Kaggle T4: float16 only, no FlashAttention 2, merge LoRA before serving, checkpoint often.
- Free APIs: cache responses, make runs resumable, back off on 429, print the request count before a
  run. Never rotate accounts or keys. Re-check limits in official docs before relying on them.

## Honesty

- Every published number comes from a file in `results/`. Never estimate or round up. Use `__` until it exists.
- Write `PREREGISTRATION.md` before evaluating, and record later changes. Publish negative results.
- Never use or imitate material from past employers or contracts. If unsure, ask.
- Credit prior work and say exactly how we differ.

## Working together

- Changed on 2026-12-27: the assistant builds all phases without stopping between them, including the
  parts first reserved for the user, who will study them afterwards. Ask only when blocked.
- For each phase, add to `LEARN.md`: the new ideas in simple English, one free official link, and 5
  interview questions with good answers.
- Prefer simple code. No abstraction until something needs it.
- Small commits. Never commit keys. Pushing to `ishaannk/silentcv` is approved. Ask before
  publishing a model or dataset, or opening a PR.
- Keep this file and `PLAN.md` up to date.
