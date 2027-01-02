# Plan and status

**Now:** all tasks, the website and the dataset are public. The vLLM load test is done.
**Next step:** the main Repair runs are on Kaggle since 2027-01-02: `qwen35b-1` and `coder30b` first, then `qwen35b-2` as far as the
quota goes. About 14 GPU hours were left that afternoon. What is missing after that runs when the quota resets on
2027-01-09, together with `python kaggle/submit.py diagnose 5` (79 answers of the thinking baseline are missing). Then read at least
30 failures, and write up everything (Phase 7). The user still has to report the TRL problem below in their own words.

| Phase | Status |
| --- | --- |
| 0 Setup | Exit check passed on 2026-12-27, locally and in [CI](https://github.com/ishaannk/silentcv/actions/runs/52083684113) |
| 1 First 8 Repair tasks | 8 of 8 built. Gate 1: too easy. Gate 2, after making them harder: hard enough. No model has seen the 5 new ones |
| 2 Agent loop, tracing, Diagnose generator | Code done. Both sandboxes agree on all tasks. Diagnose dataset done: 440 train, 60 dev, 240 test |
| 3 Full benchmark | `scripts/report.py` builds the tables. Diagnose: `gpt-oss-120b` done (50.6% on unseen bugs), `gpt-oss-20b` still answering. Repair: queued on Kaggle for 2027-01-02 |
| 4 Fine-tuning | Done, negative result: 0% on unseen bugs with all 3 seeds. The thinking baseline is still missing from the table. GRPO not tried |
| 5 vLLM serving | Done on 2027-01-01. vLLM is slower than Hugging Face for our long prompts on a T4, and faster for short ones. See `results/TABLES.md` |
| 6 Publish | [Website](https://ishaannk.github.io/silentcv/) with trace viewer, rebuilt on every push. [Dataset](https://huggingface.co/datasets/iskk/silentcv-diagnose) published on 2026-12-31. README done. Left: the model page (after the thinking baseline) and one upstream report |
| 7 Interviews | Not started |

## Free limits, checked 2026-12-27 in official docs

| Service | Limit |
| --- | --- |
| [Kaggle GPU](https://www.kaggle.com/docs/efficient-gpu-usage) | 30 h a week, sometimes more. [12 h per session, 20 GB saved output, 20 min idle limit while editing](https://www.kaggle.com/docs/notebooks). GPU: 2x T4. [The P100 is retired, although that page still lists it](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) |
| [OpenRouter](https://openrouter.ai/docs/api/reference/limits) `:free` models | 20 requests a minute, 50 a day |
| [Groq](https://console.groq.com/docs/rate-limits) | gpt-oss-120b, gpt-oss-20b, qwen3.8-27b: 10 requests a minute, 100 a day, 8K tokens a minute, 200K tokens a day, each. The page is ambiguous about which plan the table shows, so confirm in the account |
| [Gemini API](https://ai.google.dev/gemini-api/docs/rate-limits) | Free tier exists. Numbers are only shown inside AI Studio: `__` |
| [Hugging Face](https://huggingface.co/docs/hub/storage-limits) | Public storage free, "best-effort" |
| [GitHub Actions](https://docs.github.com/en/billing/concepts/product-billing/github-actions) | Standard runners free on public repos |
| [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits) | Site up to 1 GB, 100 GB a month soft bandwidth limit |

## Decisions

- **Harbor 0.31.0, pinned in `uv.lock`.** The global install is 0.18.0 and is left alone. New tasks use
  schema 1.4 and a separate verifier container by default.
- **Python 3.12** everywhere, base image pinned by digest.
- **Every task gets an oracle run (must score 1) and a do-nothing run (must score 0).**
- **The difficulty gate runs after 3 tasks, not 8** (agreed 2026-12-27), so we learn early if tasks are
  too easy. The pass mark is in `PREREGISTRATION.md`.
- **The assistant builds everything first, the user studies afterwards** (2026-12-27). See `LEARN.md`.
- **Grading isolation:** `tests/grade.py` runs the agent's code as an unprivileged user and computes the
  score itself. The same file is copied into every task.
- **Shared image layers:** all task Dockerfiles start with the same lines, so Docker stores PyTorch once.
- **Fine-tuning model: Qwen3-4B.** Apache 2.0, a standard architecture, and it fits one T4 in float16.
  Looked at and not chosen: Qwen3-1.7B (weaker, the fallback if time runs out), SmolLM3-3B and Granite 4.1 3B
  (less used), Qwen3.5-2B and 4B (newer mixed attention, more risk on a T4), Qwen2.5-Coder-3B (licence is
  not Apache).
- **TRL defaults that would have hurt us:** `max_length` is 1024 and cuts off our answers, and `bf16` is on.
- **Qwen3.6-35B-A3B in 4 bits fits two T4s, but only just:** the weights take 10.7 GB per card. The first try
  left 0.12 GB for the KV cache and 0.42 GB was needed. The gate job uses more of the card and no graph cache.
  The first start on a new machine needs about 0.5 GB more per card and fails, the second one works.
- **Kaggle jobs are submitted with `python kaggle/submit.py NAME HOURS`,** which ties them to a commit. The
  launch script is stored when a job is submitted, but the code is downloaded when it starts. One gate
  run failed because I changed a setting while it was waiting. At most 2 GPU jobs can wait or run at once.
- **Repair stops at 8 tasks and 2 models** (agreed 2026-12-29), because 30 tasks need about 60 GPU hours per
  model. The Diagnose track compares more models.
- **To continue the Groq answers after a restart:** run `python -m silentcv.run_diagnose` for `openai/gpt-oss-120b` and
  `openai/gpt-oss-20b` with `--name groq_<model> --url https://api.groq.com/openai/v1 --key GROQ_API_KEY --splits
  test_family test_both test_template --max-tokens 3500 --jobs 1 --budget 40 --yes`. Finished answers are kept.
- **Bugs that do not matter are removed.** `scripts/leave_one_bug_in.py` repairs all bugs but one and scores the
  result. While building the last 5 tasks it threw out four bugs: a leak that helped by accident, a threshold that was
  tuned on balanced data, a threshold that was right by luck, and averaged masks that cost 0.015.
- **A task must also pass on a busy machine.** With 6 checks at once on the laptop, `part-finder` and `gesture-clips` first
  missed the training limit of 40 s. They train for fewer rounds now. Run the checks with at most 4 jobs.
- **Upstream report: TRL's SFTTrainer silently drops examples** (found and reproduced 2026-12-31 with 1.20.0, the code on main
  is the same). The default `max_length` is 1024. If the prompt alone is longer, the whole example is removed, with only a
  progress bar. 92 of our long programs plus 8 short examples became 8 examples, and training finished without a warning. With only
  long examples it stops with `num_samples=0`, which does not name `max_length`. We avoided this in our own training with a
  length check. Harbor's Windows encoding problem was the first idea, but pull request 5076 already covers it. TRL and
  Harbor both want people to understand and write their reports themselves, and TRL wants an issue before a pull request.
- The user allowed the use of their own Kaggle account for private notebooks of this project (2026-12-31).
- `PROMPT.md` stays out of git because it holds personal planning.
- The name `silentcv` was unused on GitHub, PyPI and Hugging Face on 2026-12-27. It is not reserved.

## Risks

1. **Tasks too easy. This has happened.** The traces of gate 1 show why: six short files that the model read
   completely, bugs that each show in one place, and in `trap-cameras` a naive fix that passed by luck. [ZenML's ML training ops benchmark](https://www.zenml.io/benchmarks/ml-training-ops.md)
   stopped because frontier agents solved nearly every task. See the difficulty gate
   decision above.
2. **Free API quota.** Assuming about 20 requests per attempt (a guess, to be measured), the Phase 1
   gate is 8 tasks x 3 attempts x 20 = 480 requests per model: 5 days on Groq, 10 on OpenRouter.
   30 tasks would be 1,800 requests: 18 and 36 days. Token limits may bind sooner. Proposal: run most
   Repair evaluation on open models in vLLM on Kaggle.
   **Measured on 2026-12-28:** gate 2 used about 6 GPU hours for 9 attempts, or 0.7 hours each. 30 tasks with 3 attempts
   need about 60 GPU hours per model, which is two weeks of quota. 8 tasks need about 16 hours per model.
3. **Untrusted agent code in the verifier.** Handled by the grading isolation above, and tested with
   `cheats/attack_grader.sh`. This covers the attacks we wrote, not every possible one.
4. **Harbor start-up cost.** The smoke task took 55 s, of which the agent ran for under 3 s. Run tasks
   in parallel.
5. **Docker layer race.** One do-nothing run failed to build its verifier with "parent snapshot does not
   exist". The missing layer was `WORKDIR /app`, shared by the agent and verifier images, and Harbor
   deletes its images after use. The tests now keep both images under a permanent tag. The cause is
   inferred: the error never came back, even without the fix, so the fix is not proven. Evaluation runs
   must build the tags first too, and must report build errors separately, never as a failed attempt.
6. **Slow machines.** On Kaggle, 4 of 12 checks first ran into the training time limit and scored 0 for that
   reason alone. Timeouts now count as errors in `scripts/check_tasks.py`, and `SILENTCV_TIME_SCALE` gives
   slow machines more time. Scores can also differ slightly between processors, so we compare pass or fail.
7. **Disk:** free space fell from 47 GB to 36 GB on 2026-12-27 while building the first tasks. Ask before
   the next big build.

## Prior work to credit (abstracts and pages read, not full papers)

- BuggyMLE, [arXiv 2611.25088](https://arxiv.org/abs/2611.25088): 6,600+ bug-injected ML repositories,
  with a model fine-tuned on them. Closest to us.
- ZenML ML training ops: 24 tasks on distributed training faults, stopped.
- The Silent Failures in Agentic Data Science, [arXiv 2610.14115](https://arxiv.org/abs/2610.14115):
  mistakes that agents make themselves, such as leakage. Found by search, not read yet.
- DeepFix, [arXiv 2603.14099](https://arxiv.org/abs/2603.14099): a testing tool for ML workflows that
  includes vision checks. Found by search, not read yet.
