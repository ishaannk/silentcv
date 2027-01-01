"""Build results/TABLES.md from the saved result files: python scripts/report.py

Every number in the README and on the site comes from here. Unfinished runs are listed without scores.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from silentcv.stats import bootstrap_interval, pass_at_k  # noqa: E402

SPLITS = ("test_family", "test_template", "test_both")
UNSEEN = ("test_family", "test_both")  # the main metric: bug families that training never shows
INSTANCES = 240
ATTEMPTS = 3
BASELINES = ("qwen3-4b_direct", "qwen3-4b_3shot", "qwen3-4b_thinking")
TUNED = "qwen3-4b_lora_seed"
SEEDS = 3


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def percent(values):
    """Mean and interval. The mean is cut after one decimal, so that a score never looks better than it is."""
    low, high = bootstrap_interval(values)
    mean = np.floor(1000 * np.mean(values) + 1e-6) / 10
    return f"{mean:.1f} [{100 * low:.1f}, {100 * high:.1f}]"


def per_instance(runs, column="correct"):
    """Mean over the runs (seeds) for every instance: {id: (split, value)}."""
    values = defaultdict(list)
    for rows in runs:
        for row in rows:
            values[row["id"], row["split"]].append(row[column])
    return {key: (split, float(np.mean(v))) for (key, split), v in values.items()}


def pick(scores, splits):
    return [value for _, (split, value) in sorted(scores.items()) if split in splits]


def diagnose(folder):
    runs = {p.stem: read(p) for p in sorted(folder.glob("*.jsonl"))}
    groups = {name: [rows] for name, rows in runs.items() if not name.startswith(TUNED)}
    tuned = [rows for name, rows in runs.items() if name.startswith(TUNED)]
    if tuned:
        groups[f"qwen3-4b fine-tuned ({len(tuned)} seeds)"] = tuned
    lines = [
        "## Diagnose", "",
        "Correct answers in percent with 95% bootstrap intervals over instances. Instances from one template are "
        "alike, so the intervals are probably too narrow. An interval from 0.0 to 0.0 means that no answer was "
        "right, not that the true value is exactly zero.", "",
        "| Run | Unseen bugs (main metric) | New bugs, known templates | Known bugs, new templates | New bugs, new templates | Class right, unseen bugs | Cut off |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]  # fmt: skip
    for name, group in groups.items():
        if any(len(rows) != INSTANCES for rows in group):
            lines.append(f"| {name} | not finished ({'/'.join(str(len(r)) for r in group)} of {INSTANCES}) | | | | | |")
            continue
        scores, kinds = per_instance(group), per_instance(group, "class")
        cut = sum(row["finish"] != "stop" for rows in group for row in rows)
        cells = [percent(pick(scores, UNSEEN)), *(percent(pick(scores, [s])) for s in SPLITS), percent(pick(kinds, UNSEEN))]
        lines.append(f"| {name} | {' | '.join(cells)} | {cut} |")
    return lines + ["", verdict(runs, tuned), ""]


def verdict(runs, tuned):
    """The rule from PREREGISTRATION.md: compare with the best baseline, instance by instance."""
    ready = all(len(runs.get(b, [])) == INSTANCES for b in BASELINES)
    trained = len(tuned) == SEEDS and all(len(rows) == INSTANCES for rows in tuned)
    if trained and not any(pick(per_instance(tuned), UNSEEN)):
        return (
            "**Does fine-tuning help?** No. No seed got a single unseen bug right, so there can be no gain over "
            "any baseline, finished or not."
        )
    if not ready or not trained:
        return "**Does fine-tuning help?** Not decided: the baselines or the seeds are not complete."
    after = pick(per_instance(tuned), UNSEEN)
    before = {b: pick(per_instance([runs[b]]), UNSEEN) for b in BASELINES}
    best = max(BASELINES, key=lambda b: np.mean(before[b]))
    gain = np.array(after) - np.array(before[best])
    helps = bootstrap_interval(gain)[0] > 0
    answer = "Yes" if helps else "No, not by the rule we fixed in advance"
    return f"**Does fine-tuning help?** {answer}. Gain over the best baseline (`{best}`) on unseen bugs: {percent(gain)} points."


def repair(folder, title):
    lines = [f"## Repair: {title}", ""]
    for path in sorted(folder.glob("*/attempts.jsonl")):
        by_task = defaultdict(list)
        for row in read(path):
            by_task[row["task"]].append(row)
        count = min(len(rows) for rows in by_task.values())
        first = next(iter(by_task.values()))[0]
        lines += [f"**{first['model']}**", "", "| Task | Passed | Scores | Turns | How it ended |", "| --- | --- | --- | --- | --- |"]
        for task, rows in sorted(by_task.items()):
            scores = ", ".join(f"{r['score']:.2f}" for r in rows)
            turns, ends = ", ".join(str(r["turns"]) for r in rows), ", ".join(r["stop"] for r in rows)
            lines.append(f"| {task} | {sum(r['passed'] for r in rows)} of {len(rows)} | {scores} | {turns} | {ends} |")
        if len(by_task) * ATTEMPTS != sum(map(len, by_task.values())) or len(by_task) < 3:
            lines += ["", "Not finished, so there is no pass rate.", ""]
            continue
        for k in sorted({1, count}):
            values = [pass_at_k(sum(r["passed"] for r in rows), len(rows), k) for rows in by_task.values()]
            lines += ["", f"pass@{k} over {len(by_task)} tasks: {percent(values)}"]
        lines.append("")
    return lines


def speed(folder):
    cut = lambda value: f"{int(value * 10) / 10:.1f}"  # noqa: E731  (speeds are never rounded up)
    lines = [
        "## Speed: vLLM and Hugging Face generate", "",
        "The fine-tuned Qwen3-4B in float16 on one T4, 128 tokens per answer. Long prompts are our real ones with about 3,400 "
        "tokens, short ones have about 30. vLLM answers clients that each send their next request at once. Hugging Face works "
        "on fixed batches of the same size.", "",
        "| Prompts | At once | vLLM, output tokens/s | Hugging Face, output tokens/s | vLLM, first token p50 (s) | p95 (s) | vLLM, whole answer p50 (s) | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]  # fmt: skip
    for kind in ("long", "short"):
        plain = {r["batch"]: r.get("output_tokens_per_second") for r in read(folder / f"generate_{kind}.jsonl")}
        for r in read(folder / f"vllm_{kind}.jsonl"):
            other = cut(plain[r["clients"]]) if plain[r["clients"]] else "out of memory"
            times = [f"{r[k]:.1f}" for k in ("first_token_p50", "first_token_p95", "latency_p50", "latency_p95")]
            lines.append(f"| {kind} | {r['clients']} | {cut(r['output_tokens_per_second'])} | {other} | {' | '.join(times)} |")
    first = read(folder / "generate_long_again.jsonl")[0]["first_token_seconds"]
    lines += ["", f"Hugging Face needs {first:.1f} s to the first token for one long prompt (one measurement, in a second run).", ""]
    return lines


def main():
    lines = ["# Results", "", "Made by `python scripts/report.py` from the files in this folder. Do not edit.", ""]
    for name, title in (("gate", "difficulty gate 1, tasks 0.1"), ("gate2", "difficulty gate 2, tasks 0.2"), ("repair", "all tasks")):
        if any((ROOT / "results" / name).glob("*/attempts.jsonl")):
            lines += repair(ROOT / "results" / name, title)
    lines += diagnose(ROOT / "results" / "diagnose")
    lines += speed(ROOT / "results" / "loadtest")
    text = "\n".join(lines).rstrip() + "\n"
    (ROOT / "results" / "TABLES.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
