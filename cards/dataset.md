---
license: mit
language: [en]
pretty_name: silentcv Diagnose
size_categories: [n<1K]
task_categories: [text-generation]
tags: [code, debugging, computer-vision, synthetic, benchmark]
configs:
  - config_name: default
    data_files:
      - {split: train, path: train.jsonl}
      - {split: dev, path: dev.jsonl}
      - {split: test_family, path: test_family.jsonl}
      - {split: test_template, path: test_template.jsonl}
      - {split: test_both, path: test_both.jsonl}
---

# silentcv Diagnose

740 small computer vision programs. Each one runs without an error and contains exactly one bug that makes its results or
its reported score wrong. The task: name the kind of bug, the file and the line.

[Code](https://github.com/ishaannk/silentcv) and [results](https://ishaannk.github.io/silentcv/)

## Splits

| Split | Programs | Kinds of bugs | Program templates |
| --- | --- | --- | --- |
| `train` | 440 | 8 | 4 |
| `dev` | 60 | the same 8 | the same 4 |
| `test_family` | 100 | 4 new ones | the same 4 |
| `test_template` | 80 | the same 8 | 2 new ones |
| `test_both` | 60 | 4 new ones | 2 new ones |

The 4 kinds that are never in `train` are `class_weight_order`, `nms_across_classes`, `resize_without_boxes` and
`train_mode_at_eval`. The main metric is the share of correct answers on `test_family` and `test_both` together.

## Fields

- `id`, `split`, `template`
- `files`: a list of `{name, content}`
- `log`: what the program printed in a real run
- `answer`: `{bug_class, file, line}`

An answer is correct when the class and the file are right and the line is at most 2 away. The prompt and the scoring are in
[`silentcv/diagnose.py`](https://github.com/ishaannk/silentcv/blob/main/silentcv/diagnose.py).

## How it was made

A generator fills 6 hand-written templates with different names, numbers and pieces of code, and puts one of 12 kinds of bugs
into each program. Every program was run on small synthetic images to get its log. No real photos, people or
company code are in the data. The templates were written with the help of an AI model.

## Limits

- 740 programs come from only 6 templates, so many of them look alike. Intervals over programs are too narrow.
- Every program has exactly one bug, and its kind is in a known list of 12. Real debugging is harder.
- The logs of detection programs often show scores close to 1.0 and reveal little.
- The test answers are public. A model that was trained on this page can know them.
- We checked that programs run, not how long an expert needs to find each bug.
