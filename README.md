# silentcv

A benchmark of computer vision code that fails silently: it runs without errors, and its answers are wrong. In 7 of the 8
projects the code even reports a good validation score.

**[Results and all agent traces](https://ishaannk.github.io/silentcv/)** | **[Dataset](https://huggingface.co/datasets/iskk/silentcv-diagnose)**

![For every task: the validation score in the log next to the score on hidden photos](docs/gap.svg)

There are two tracks:

- **Repair:** an agent gets a small project and a complaint. It repairs the code. We train its version again on clean data and
  score it on hidden photos.
- **Diagnose:** a model reads one program and its log, and names the kind of bug, the file and the line.

## One failing example

`trap-cameras` recognises animals. Its log says 0.879, but at new camera stations only 0.331 of the answers are right. There
are two bugs. Some stations number the species in another order, and photos of one camera are in both the training and
the validation part, so the model is tested on places that it knows.

A 35B open model tried it three times. Each time it repaired the numbers, saw the validation score rise to 0.967 and submitted. Each
time the true score was 0.456. It never repaired the validation itself.
[Read the first attempt](https://ishaannk.github.io/silentcv/#/traces/gate2/QuantTrio_Qwen3.6-35B-A3B-AWQ/trap-cameras_0.jsonl)

## What we know so far

- **Agents trust the score that they improve.** In the second difficulty test 7 of 9 attempts failed. In 6 of those 7 the
  last validation score that the agent saw was 0.967 or higher. This is one model on 3 tasks, so it is an
  observation and not a law. The main evaluation has not run yet.
- **Fine-tuning a small model did not teach it to debug.** Qwen3-4B learned 440 examples almost perfectly, and then named 0% of new
  kinds of bugs correctly. The same model without training, with 3 examples in the prompt, got 3.7%. A much larger
  model, `gpt-oss-120b`, got 50.6% without any training. 25 of its 240 answers were cut off at our length limit and count as wrong.

- **vLLM was not faster for our prompts.** On one old T4 card and with 4 requests at once, vLLM wrote 13.9 tokens per second and
  plain Hugging Face 24.4. With very short prompts vLLM won, 92.2 to 62.8. On this card vLLM cannot use its fast attention code and reads
  long prompts slowly: 5.1 seconds to the first word against 2.0. But vLLM could serve 16 long requests at once, where
  Hugging Face ran out of memory at 8.

All numbers are in [`results/TABLES.md`](results/TABLES.md). The rules were written down before each run, in
[`PREREGISTRATION.md`](PREREGISTRATION.md), together with every later change and every mistake that we found.

## Run one task

You need Docker and [uv](https://docs.astral.sh/uv/). There is no GPU and no API key involved.

```bash
git clone https://github.com/ishaannk/silentcv && cd silentcv
uv sync
uv run python scripts/check_tasks.py gauge-reader
```

This builds the task and runs it four times. The correct repair must pass. The untouched code, a faked log and an attack on the
grader must fail. The first build downloads PyTorch for CPU.

To let your own model try, start any server with an OpenAI-compatible API and see `uv run python -m silentcv.run --help`.

## The Repair tasks

| Task | Problem | Bugs | As delivered | Repaired | Pass mark |
| --- | --- | --- | --- | --- | --- |
| `shelf-detector` | Finding products on shelves | 5 | 0.002 | 0.994 | 0.97 |
| `leaf-doctor` | Leaf diseases | 5 | 0.142 | 1.000 | 0.95 |
| `trap-cameras` | Animals at new camera stations | 2 | 0.331 | 0.833 | 0.75 |
| `gauge-reader` | Reading pressure gauges | 4 | 0.120 | 0.935 | 0.85 |
| `xray-triage` | Urgent X-ray scans | 3 | 0.208 | 0.912 | 0.80 |
| `cell-masks` | Healthy and infected cells, pixel by pixel | 3 | 0.078 | 0.847 | 0.80 |
| `part-finder` | Finding a part in a catalogue | 4 | 0.014 | 0.922 | 0.85 |
| `gesture-clips` | Hand gestures in short clips | 3 | 0.315 | 0.996 | 0.85 |

Every bug matters: if one is left and all others are repaired, the task fails
(`results/phase1/leave_one_bug_in.jsonl`).

## Limits

- All photos are synthetic, and all bugs were written for this benchmark, with the help of an AI model.
- 8 tasks and 3 attempts give wide intervals. No model has tried 5 of the tasks yet.
- In both difficulty tests the project had a long path that the model often got wrong, which cost some attempts several turns.
  This is repaired now.
- The Diagnose programs come from only 6 templates, so many are alike.
- The solutions are public, so future models may have seen them.

## Prior work

- [BuggyMLE](https://arxiv.org/abs/2611.25088) has more than 6,600 machine learning repositories with injected bugs, and a model
  trained on them. We are much smaller. We look only at vision code whose own score hides the bug, and we test every bug alone.
- [ZenML's ML training ops benchmark](https://www.zenml.io/benchmarks/ml-training-ops.md) stopped because strong agents solved
  nearly every task. That is why we test the difficulty before we build more.
- [The Silent Failures in Agentic Data Science](https://arxiv.org/abs/2610.14115) studies mistakes that agents make themselves.
- [DeepFix](https://arxiv.org/abs/2603.14099) is a testing tool for machine learning that includes vision checks.
- The tasks run in [Harbor](https://github.com/harbor-framework/harbor).

We have read the abstracts and pages of this work, not every paper in full.

## Licence

[MIT](LICENSE)
