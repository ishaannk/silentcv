# Results

Made by `python scripts/report.py` from the files in this folder. Do not edit.

## Repair: difficulty gate 1, tasks 0.1

**cyankiwi/Qwen3.8-27B-AWQ-INT4**

| Task | Passed | Scores | Turns | How it ended |
| --- | --- | --- | --- | --- |
| shelf-detector | 1 of 1 | 1.00 | 22 | submitted |

Not finished, so there is no pass rate.

**QuantTrio/Qwen3.6-35B-A3B-AWQ**

| Task | Passed | Scores | Turns | How it ended |
| --- | --- | --- | --- | --- |
| leaf-doctor | 3 of 3 | 1.00, 1.00, 1.00 | 38, 37, 27 | submitted, submitted, submitted |
| shelf-detector | 3 of 3 | 1.00, 1.00, 1.00 | 28, 29, 39 | submitted, submitted, submitted |
| trap-cameras | 2 of 3 | 0.90, 0.90, 0.59 | 26, 28, 40 | submitted, submitted, turn_limit |

pass@1 over 3 tasks: 88.8 [66.7, 100.0]

pass@3 over 3 tasks: 100.0 [100.0, 100.0]

## Repair: difficulty gate 2, tasks 0.2

**QuantTrio/Qwen3.6-35B-A3B-AWQ**

| Task | Passed | Scores | Turns | How it ended |
| --- | --- | --- | --- | --- |
| leaf-doctor | 1 of 3 | 1.00, 0.12, 0.00 | 40, 40, 40 | turn_limit, turn_limit, turn_limit |
| shelf-detector | 1 of 3 | 0.32, 0.62, 0.99 | 40, 40, 39 | turn_limit, turn_limit, submitted |
| trap-cameras | 0 of 3 | 0.46, 0.46, 0.46 | 32, 27, 31 | submitted, submitted, submitted |

pass@1 over 3 tasks: 22.2 [0.0, 33.3]

pass@3 over 3 tasks: 66.6 [0.0, 100.0]

## Diagnose

Correct answers in percent with 95% bootstrap intervals over instances. Instances from one template are alike, so the intervals are probably too narrow. An interval from 0.0 to 0.0 means that no answer was right, not that the true value is exactly zero.

| Run | Unseen bugs (main metric) | New bugs, known templates | Known bugs, new templates | New bugs, new templates | Class right, unseen bugs | Cut off |
| --- | --- | --- | --- | --- | --- | --- |
| groq_gpt-oss-120b | 50.6 [42.5, 58.1] | 52.0 [42.0, 62.0] | 40.0 [28.7, 51.2] | 48.3 [35.0, 61.7] | 58.7 [50.6, 66.2] | 25 |
| groq_gpt-oss-20b | not finished (209 of 240) | | | | | |
| qwen3-4b_3shot | 3.7 [1.2, 6.9] | 5.0 [1.0, 10.0] | 8.7 [3.8, 15.0] | 1.6 [0.0, 5.0] | 6.8 [3.1, 11.2] | 0 |
| qwen3-4b_direct | 1.2 [0.0, 3.1] | 0.0 [0.0, 0.0] | 2.5 [0.0, 6.2] | 3.3 [0.0, 8.3] | 6.8 [3.1, 11.2] | 0 |
| qwen3-4b_thinking | not finished (161 of 240) | | | | | |
| qwen3-4b fine-tuned (3 seeds) | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 21.2 [12.9, 30.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 |

**Does fine-tuning help?** No. No seed got a single unseen bug right, so there can be no gain over any baseline, finished or not.

## Speed: vLLM and Hugging Face generate

The fine-tuned Qwen3-4B in float16 on one T4, 128 tokens per answer. Long prompts are our real ones with about 3,400 tokens, short ones have about 30. vLLM answers clients that each send their next request at once. Hugging Face works on fixed batches of the same size.

| Prompts | At once | vLLM, output tokens/s | Hugging Face, output tokens/s | vLLM, first token p50 (s) | p95 (s) | vLLM, whole answer p50 (s) | p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| long | 1 | 10.3 | 14.1 | 5.1 | 8.1 | 11.7 | 15.1 |
| long | 4 | 13.9 | 24.4 | 12.2 | 23.4 | 38.0 | 47.3 |
| long | 8 | 15.8 | out of memory | 14.5 | 33.5 | 64.2 | 87.8 |
| long | 16 | 15.5 | out of memory | 50.8 | 81.4 | 124.4 | 181.7 |
| short | 1 | 17.8 | 17.7 | 0.1 | 0.1 | 7.4 | 9.6 |
| short | 4 | 92.2 | 62.8 | 0.1 | 0.1 | 5.6 | 5.6 |
| short | 8 | 170.7 | 124.1 | 0.2 | 0.2 | 6.0 | 6.1 |
| short | 16 | 300.0 | 242.3 | 0.4 | 0.4 | 6.8 | 6.8 |

Hugging Face needs 2.0 s to the first token for one long prompt (one measurement, in a second run).
