# Results

Made by `python scripts/report.py` from the files in this folder. Do not edit.

## Diagnose

Correct answers in percent with 95% bootstrap intervals over instances. Instances from one template are alike, so the intervals are probably too narrow. An interval from 0.0 to 0.0 means that no answer was right, not that the true value is exactly zero.

| Run | Unseen bugs (main metric) | New bugs, known templates | Known bugs, new templates | New bugs, new templates | Class right, unseen bugs | Cut off |
| --- | --- | --- | --- | --- | --- | --- |
| groq_gpt-oss-120b | not finished (48 of 240) | | | | | |
| groq_gpt-oss-20b | not finished (44 of 240) | | | | | |
| qwen3-4b_3shot | 3.8 [1.2, 6.9] | 5.0 [1.0, 10.0] | 8.8 [3.8, 15.0] | 1.7 [0.0, 5.0] | 6.9 [3.1, 11.2] | 0 |
| qwen3-4b_direct | 1.2 [0.0, 3.1] | 0.0 [0.0, 0.0] | 2.5 [0.0, 6.2] | 3.3 [0.0, 8.3] | 6.9 [3.1, 11.2] | 0 |
| qwen3-4b fine-tuned (3 seeds) | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 21.2 [12.9, 30.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 |

**Does fine-tuning help?** No. No seed got a single unseen bug right, so there can be no gain over any baseline, finished or not.
