---
license: apache-2.0
base_model: Qwen/Qwen3-4B
library_name: peft
pipeline_tag: text-generation
tags: [lora, trl, code, debugging, computer-vision, negative-result]
---

# Qwen3-4B, fine-tuned to find silent bugs in vision code

**This is a negative result. Do not use this model to find bugs.** It learned the bugs from its training data by heart and does
not find new ones. We publish it so that others can check and study this.

| Correct answers, 95% interval | New kinds of bugs | Known kinds, new programs |
| --- | --- | --- |
@@TABLE@@

The numbers are means over 3 training runs with different seeds. On its own development data the model predicts at least 99.7% of the
tokens of an answer correctly. That number looked perfect and said nothing about new bugs. A third baseline, Qwen3-4B with
thinking, is not finished.

## Training

LoRA with rank 16 and alpha 32 on 440 programs of the silentcv Diagnose dataset, 3 epochs, learning rate 1e-4, float16, on one Kaggle
T4. The checkpoint was chosen by the loss on `dev`. The script is
[`training/train_lora.py`](https://github.com/ishaannk/silentcv/blob/main/training/train_lora.py), the rules that we
fixed before the run are in
[`PREREGISTRATION.md`](https://github.com/ishaannk/silentcv/blob/main/PREREGISTRATION.md).

## Why it probably failed

The training data has 8 kinds of bugs in 4 program templates. Learning which template goes with which answer is
easier than learning to debug. We have not tested this explanation.
