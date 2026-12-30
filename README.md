# silentcv

A benchmark of computer vision pipelines that fail silently: the code runs without errors, and the answers are wrong. In 7
of the 8 tasks the project even reports a good validation score. Work in progress.

- **Repair:** an agent gets a small project and a complaint ("close to 1.0 in validation, wrong in the field"). It repairs the
  code. We then train the project again on clean data and score it on hidden photos.
- **Diagnose:** a model reads one program and its log, and names the kind of bug, the file and the line.

**[See the results and read the agents' traces](https://ishaannk.github.io/silentcv/)**

## Repair tasks

| Task | Problem | Bugs | As delivered | Repaired | Pass mark |
| --- | --- | --- | --- | --- | --- |
| `shelf-detector` | Finding products on shelves | 5 | 0.002 | 0.995 | 0.97 |
| `leaf-doctor` | Leaf diseases | 5 | 0.142 | 1.000 | 0.95 |
| `trap-cameras` | Animals at new camera stations | 2 | 0.332 | 0.833 | 0.75 |
| `gauge-reader` | Reading pressure gauges | 4 | 0.120 | 0.935 | 0.85 |
| `xray-triage` | Urgent X-ray scans | 3 | 0.209 | 0.912 | 0.80 |
| `cell-masks` | Healthy and infected cells, pixel by pixel | 3 | 0.079 | 0.848 | 0.80 |
| `part-finder` | Finding a part in a catalogue | 4 | 0.015 | 0.923 | 0.85 |
| `gesture-clips` | Hand gestures in short clips | 3 | 0.316 | 0.997 | 0.85 |

The scores come from `results/phase1/checks_docker.jsonl`. All photos are synthetic. A task runs on one CPU core without
internet. Every single bug matters: if one is left and all others are repaired, the task fails
(`results/phase1/leave_one_bug_in.jsonl`).

## Results so far

All tables are in [`results/TABLES.md`](results/TABLES.md). The rules were written down before each run, in
[`PREREGISTRATION.md`](PREREGISTRATION.md). The main Repair evaluation has not run yet.

## Try it

Needs Docker and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python scripts/check_tasks.py gauge-reader   # the repair must pass, untouched code and cheats must fail
```

## Licence

[MIT](LICENSE)
