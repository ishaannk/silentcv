# Preregistration

Written before any model was run. Later changes go into the log at the bottom, with a reason.

## Difficulty gate (Phase 1)

- **Tasks:** `shelf-detector`, `leaf-doctor` and `trap-cameras`, version 0.1.0.
- **Models:** the two strongest models we can use for free on the day. Names are added here before the run.
  1. `QuantTrio/Qwen3.6-35B-A3B-AWQ`, a 4-bit version of Qwen3.6-35B-A3B, in vLLM on two Kaggle T4s, with
     thinking on, at most 40 turns and temperature 0.7. Its context is 65,536 tokens, or 40,960 or 32,768
     if that does not fit into memory. We report which one was used.
  2. `cyankiwi/Qwen3.8-27B-AWQ-INT4`, a 4-bit version of Qwen3.8-27B, with the same settings and a context
     of 65,536 or 40,960 tokens. Added on 2026-12-28, before any gate result.
- **Attempts:** 3 per task and model, so 18 in total.
- **Solved task:** at least 2 of 3 attempts get reward 1.
- **Too easy:** one of the models solves all 3 tasks. We then make the tasks harder and repeat the gate
  before building more.
- **Not counted as attempts:** runs that end because of an API limit or a Docker error. They are repeated,
  and we report how many there were. A model that runs out of turns or time has failed.

### Result, 2026-12-28: too easy

`Qwen3.6-35B-A3B` in 4 bits, with a context of 40,960 tokens, solved all 3 tasks and passed 8 of 9 attempts. The
rule above says that the tasks are too easy. `Qwen3.8-27B` finished only 1 attempt, a pass, before the time
limit of the session. That cannot change the verdict, so its other attempts are not repeated. The files are
in `results/gate/`.

## Second difficulty gate (Phase 1)

Written on 2026-12-28, before any model saw version 0.2 of the tasks.

- **Tasks:** the same three, version 0.2. Each now has 2 to 5 bugs. For every bug we measured that the task still
  fails when all others are repaired
  (`results/phase1/leave_one_bug_in.jsonl`).
- **Model and settings:** `QuantTrio/Qwen3.6-35B-A3B-AWQ` exactly as in gate 1: context 40,960, 40 turns,
  temperature 0.7, 3 attempts per task. Only this one, because 8 GPU hours are left until 2 January.
- **Too easy:** the model solves all 3 tasks (at least 2 of 3 attempts each). Same rule as before.
- **Also reported:** how many attempts ended at the turn limit. If most failures end there, the tasks may be
  long rather than hard, and we say so.
- **If the session ends early,** the missing attempts are run after 2 January. Without them there is no verdict,
  unless it can no longer change.

### Result, 2026-12-28: not too easy

The model passed 2 of 9 attempts and solved none of the 3 tasks. Four of the 7 failures ended at the turn limit, all
in `shelf-detector` and `leaf-doctor`. As announced: these two may be long rather than hard, and more turns could
change their result. The 3 failures in `trap-cameras` ended because the model submitted.

Not planned in advance, so only an observation: 6 of the 7 failures have exactly the score that we measured with
one single bug left in (`results/phase1/leave_one_bug_in.jsonl`). In `trap-cameras` this was the leak between
train and validation, all three times. The files are in `results/gate2/`.

## Diagnose track

- **Instances:** made by `diagnose/generate.py` from 6 program templates and 12 bug families. Every
  program contains exactly one bug and every log comes from a real run.
- **Never seen in training:** the families `class_weight_order`, `nms_across_classes`,
  `resize_without_boxes` and `train_mode_at_eval`, and the templates `crop_config` and `cells_onefile`.
- **Splits:** `train` 440, `dev` 60, `test_family` 100 (new bugs, known templates), `test_template` 80
  (known bugs, new templates), `test_both` 60 (new bugs, new templates).
- **Main metric:** share of correct answers on `test_family` and `test_both` together. An answer is correct
  when the bug class and the file are right and the line is at most 2 away.
- **Also reported:** each split alone, and class, file and line separately.
- **Intervals:** 95% bootstrap over instances. Instances from one template are alike, so these intervals are
  probably too narrow. We say so next to the results.
- **Known limits:** all prompts list the 12 classes, including the held-out ones. The held-out set has only
  4 families and 2 templates. Detection scores are often close to 1.0, so those logs reveal little.
- **Model:** `Qwen/Qwen3-4B`, Apache 2.0. LoRA rank 16, 3 epochs, 3 seeds. The checkpoint is chosen by the
  loss on `dev`. The test splits are not looked at while choosing settings.
- **Baselines, all with the untouched model:** a direct answer, a prompt with 3 solved training examples, and
  a direct question with the model's thinking mode on (up to 8,192 tokens).
- **Fine-tuning helps** if the lower end of the 95% interval for the paired difference to the best of the
  three baselines is above 0 on the main metric. The fine-tuned score of an instance is its mean over
  the seeds. Otherwise we report that it did not help.

### Larger models on Diagnose

- **Models, on Groq's free plan:** `openai/gpt-oss-120b`, `openai/gpt-oss-20b` and `qwen/qwen3.8-27b`.
- **Settings:** one direct question, temperature 0, default reasoning, at most 3,500 output tokens. The plan
  allows 8,000 tokens per request, input included. An answer that is cut off counts as wrong, and we report
  how often that happens.
- **Order:** `test_family`, `test_both`, `test_template`. The daily limits spread this over several days. We
  publish a model's result only when all 240 answers are there.

## Main evaluation (Phase 3)

Written on 2026-12-30, before any model saw the five new tasks.

- **Tasks:** all 8. `shelf-detector`, `leaf-doctor` and `trap-cameras` in version 0.2, and `gauge-reader`,
  `xray-triage`, `cell-masks`, `part-finder` and `gesture-clips` in version 0.1. For every bug we measured that the task
  fails when only this bug is left (`results/phase1/leave_one_bug_in.jsonl`).
- **Models:** `QuantTrio/Qwen3.6-35B-A3B-AWQ` with the settings of gate 2 (context 40,960, 40 turns, temperature 0.7),
  and `openai/gpt-oss-20b` with the same turns and temperature. If the second one does not run on two T4s, we name another
  one in the log below before it makes any attempt.
- **Attempts:** 3 per task and model, all new. The attempts of the gates are not reused: the gate chose these tasks
  because the model failed on them, so its results are too low on purpose.
- **Main metric:** pass@1, averaged over tasks, with a 95% bootstrap interval over tasks. Also pass@3.
- **Not counted as attempts:** as in the gates, runs that end because of an API limit or a sandbox error.
- **Question fixed in advance:** gate 2 suggested that agents stop one bug too early and trust a validation score that
  is itself broken. We test it like this. For every failed attempt that the model submitted, we compare its score with
  the scores in `leave_one_bug_in.jsonl` (same task, seed 0, difference at most 0.005). We report the share of matches. We
  also report, for `trap-cameras` and `gesture-clips`, how often the split between train and validation was
  repaired. In these two tasks the broken split makes the project choose the wrong input.
- **Labels for failures:** a person reads the traces of at least 30 failed attempts, or of all if there are fewer, and
  gives each one main reason. The list of reasons is written down before the reading starts.
- **Turn limit:** we report how many failures ended there. Those tasks may be long rather than hard.
- **Limits known now:** 8 tasks give wide intervals. All data is synthetic. One group of people wrote all bugs.

## Changes

- 2027-01-02: the thinking baseline reached the time limit of its job after 161 of 240 answers. This time they were saved. We
  ask only the missing 79, with the same settings, when there is GPU time again (after 2027-01-09). It has no score until then.
- 2027-01-01: the speed test with our real prompts (about 3,400 tokens in, 128 out) was slower in vLLM than in plain Hugging Face
  `generate`. We did not expect that, so this is an explanation made afterwards: on a T4, vLLM cannot use its fast attention code
  and reads long prompts slowly. To test it we run both again with short prompts. If the explanation is right, vLLM must
  win there. We publish both results, whatever comes out. **Result:** it won with 4, 8 and 16 requests at once (92.2 against 62.8
  output tokens per second with 4) and was equal with one. Hugging Face needed 2.0 s to the first token of a long prompt, vLLM 5.1 s.
- 2027-01-01: `openai/gpt-oss-20b` cannot be the second model of the main evaluation. Its weights are in a format (MXFP4) that
  vLLM does not support on T4 cards ([source](https://github.com/vllm-project/vllm/pull/29901)). The new second model is
  `QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ`, a 4-bit version of a model made for coding agents. It has the same
  context, turns and temperature as the first one, but no thinking mode. Chosen because it fits two T4 cards with room for the
  conversation. Both models are from the Qwen family, so the result says little about other families. Neither had made an
  attempt in the main evaluation when this was written.
- 2026-12-30: we found a flaw in the folder sandbox that both gates used. The project was at a path like
  `/tmp/silentcv-x_2c8d2l/app`. The model often left out the last part and got "Permission denied". In 3 of the 4 failures
  of gate 2 that ended at the turn limit, it ran 5 to 9 commands before it saw the project. The verdict does not change:
  "too easy" needs all 3 tasks solved, and in `trap-cameras` the model submitted all 3 wrong repairs before the turn
  limit. But `leaf-doctor` and `shelf-detector` may look harder than they are. The project now has a short path
  that the agent can list. The main evaluation uses the repaired sandbox.
- 2026-12-30: the instruction of `trap-cameras` said that the project reports "above 0.9" in validation. The log in
  the task says 0.879, so the text now says "about 0.88" (version 0.2.1). Code, data and grading did not change. In gate 2
  the model read the wrong sentence, but it also saw the right number in the log.
- 2026-12-28: the first try of gate 2 ended before any question was asked, because the server ran out of memory
  while starting. We start it again with the same settings. Nothing about the experiment changed.
- 2026-12-28: the second run of the baselines finished the direct and the 3-example prompts. The thinking
  baseline stopped after 14 answers, because our client gave up on every answer after 10 minutes. We
  repeat only the thinking baseline, from the start, with a limit of one hour. The 14 answers are not used.
- 2026-12-27: Groq's free plan cannot run Repair. In a trial with `gpt-oss-120b` on `leaf-doctor`, a request
  reached 10,081 tokens and the plan allows 8,000. The trial is not counted. The second gate model must
  run on Kaggle.
- 2026-12-27: `qwen/qwen3.8-27b` is dropped from the Groq runs after 5 answers. Its limit is 1,000 output
  tokens per minute, so requests with our 3,500 token limit are refused. We did not lower the limit for one
  model only. Its 5 answers are not used.
- 2026-12-27: the first run of the Diagnose baselines was cut off at its time limit. Its answers were not saved,
  only the printed summaries of two baselines: 0 to 9% correct. We run all three baselines again with
  the same prompts and settings, but with one model copy per GPU. The definitions above did not change.
