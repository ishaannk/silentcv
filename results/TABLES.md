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

pass@1 over 3 tasks: 88.9 [66.7, 100.0]

pass@3 over 3 tasks: 100.0 [100.0, 100.0]

## Repair: difficulty gate 2, tasks 0.2

**QuantTrio/Qwen3.6-35B-A3B-AWQ**

| Task | Passed | Scores | Turns | How it ended |
| --- | --- | --- | --- | --- |
| leaf-doctor | 1 of 3 | 1.00, 0.12, 0.00 | 40, 40, 40 | turn_limit, turn_limit, turn_limit |
| shelf-detector | 1 of 3 | 0.32, 0.62, 0.99 | 40, 40, 39 | turn_limit, turn_limit, submitted |
| trap-cameras | 0 of 3 | 0.46, 0.46, 0.46 | 32, 27, 31 | submitted, submitted, submitted |

pass@1 over 3 tasks: 22.2 [0.0, 33.3]

pass@3 over 3 tasks: 66.7 [0.0, 100.0]

## Diagnose

Correct answers in percent with 95% bootstrap intervals over instances. Instances from one template are alike, so the intervals are probably too narrow. An interval from 0.0 to 0.0 means that no answer was right, not that the true value is exactly zero.

| Run | Unseen bugs (main metric) | New bugs, known templates | Known bugs, new templates | New bugs, new templates | Class right, unseen bugs | Cut off |
| --- | --- | --- | --- | --- | --- | --- |
| groq_gpt-oss-120b | not finished (175 of 240) | | | | | |
| groq_gpt-oss-20b | not finished (140 of 240) | | | | | |
| qwen3-4b_3shot | 3.8 [1.2, 6.9] | 5.0 [1.0, 10.0] | 8.8 [3.8, 15.0] | 1.7 [0.0, 5.0] | 6.9 [3.1, 11.2] | 0 |
| qwen3-4b_direct | 1.2 [0.0, 3.1] | 0.0 [0.0, 0.0] | 2.5 [0.0, 6.2] | 3.3 [0.0, 8.3] | 6.9 [3.1, 11.2] | 0 |
| qwen3-4b fine-tuned (3 seeds) | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 21.2 [12.9, 30.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 |

**Does fine-tuning help?** No. No seed got a single unseen bug right, so there can be no gain over any baseline, finished or not.
