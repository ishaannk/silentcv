"""Collect everything the website shows: python scripts/site_data.py

Writes site/public/data.json and docs/gap.svg (the chart in the README) and copies the traces. Every number comes from results/.
"""

import json
import re
import shutil
from collections import defaultdict

from report import ATTEMPTS, INSTANCES, ROOT, SPLITS, TUNED, UNSEEN, per_instance, percent, pick, read, verdict

from silentcv.stats import pass_at_k

PUBLIC = ROOT / "site" / "public"
TASKS = {  # what it does, what its score means
    "gauge-reader": ("Reads pressure gauges", "share of close readings"),
    "leaf-doctor": ("Names leaf diseases", "accuracy"),
    "trap-cameras": ("Recognises animals at new camera stations", "accuracy"),
    "xray-triage": ("Marks urgent X-ray scans", "F1 score"),
    "cell-masks": ("Colours infected cells", "mean IoU"),
    "part-finder": ("Finds a machine part in a catalogue", "accuracy"),
    "gesture-clips": ("Recognises hand gestures in clips", "accuracy"),
    "shelf-detector": ("Finds products on shop shelves", "mAP50"),
}
RUNS = {
    "gate": ("First difficulty test, easier tasks (version 0.1)", 3),
    "gate2": ("Second difficulty test, harder tasks (version 0.2)", 3),
    "repair": ("Main evaluation, all 8 tasks", 8),
}
SCORE = re.compile(r"val (?:accuracy|mAP50|F1|mean IoU) ([\d.]+\d)")


def interval(values):
    """The same text as in results/TABLES.md, such as "3.7 [1.2, 6.9]", in the words of the website."""
    mean, low, high = re.findall(r"-?[\d.]+", percent(values))
    return f"{mean}% ({low} to {high})"


def tasks():
    checks = {(r["task"], r["attempt"]): r for r in read(ROOT / "results/phase1/checks_docker.jsonl")}
    reported = {r["task"]: r["reported"] for r in read(ROOT / "results/phase1/reported.jsonl")}
    left = defaultdict(list)
    for r in read(ROOT / "results/phase1/leave_one_bug_in.jsonl"):
        if r["left_in"].startswith("bug") and r["seed"] == 0:
            left[r["task"]].append(r["score"])
    for name, (does, metric) in TASKS.items():
        text = (ROOT / "tasks" / name / "instruction.md").read_text(encoding="utf-8")
        yield {
            "name": name, "does": does, "metric": metric, "complaint": " ".join(text.split("\n\n")[0].replace("`", "").split()),
            "reported": reported[name], "hidden": checks[name, "nothing"]["score"], "repaired": checks[name, "oracle"]["score"],
            "pass_mark": checks[name, "oracle"]["threshold"], "one_bug_left": left[name],
        }  # fmt: skip


def last_validation(trace):
    """The best validation score in the last output that had any. It is what the agent believed at the end."""
    for span in reversed(trace):
        found = SCORE.findall(str(span["attributes"].get("silentcv.result", "")))
        if found:
            return max(map(float, found))
    return None


def runs():
    for run, (title, wanted) in RUNS.items():
        for path in sorted((ROOT / "results" / run).glob("*/attempts.jsonl")):
            by_task, attempts = defaultdict(list), []
            for r in sorted(read(path), key=lambda r: (r["task"], r["attempt"])):
                file = f"traces/{run}/{path.parent.name}/{r['task']}_{r['attempt']}.jsonl"
                source = path.parent / "traces" / f"{r['task']}_{r['attempt']}.jsonl"
                target = PUBLIC / file
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                by_task[r["task"]].append(r["passed"])
                keep = {k: r[k] for k in ("task", "attempt", "score", "threshold", "passed", "stop", "turns", "seconds")}
                attempts.append(keep | {"trace": file, "believed": last_validation(read(source))})
            done = len(by_task) == wanted and all(len(v) == ATTEMPTS for v in by_task.values())
            rate = interval([pass_at_k(sum(v), len(v), 1) for v in by_task.values()]) if done else None
            yield {"run": run, "title": title, "model": r["model"], "attempts": attempts, "pass_at_1": rate}


def diagnose():
    files = {p.stem: read(p) for p in sorted((ROOT / "results/diagnose").glob("*.jsonl"))}
    groups = {name: [rows] for name, rows in files.items() if not name.startswith(TUNED)}
    tuned = [rows for name, rows in files.items() if name.startswith(TUNED)]
    groups[f"qwen3-4b fine-tuned ({len(tuned)} seeds)"] = tuned
    rows = []
    for name, group in groups.items():
        answered = min(len(r) for r in group)
        row = {"name": name.removeprefix("groq_"), "answered": answered, "of": INSTANCES}
        if answered == INSTANCES:
            scores = per_instance(group)
            row |= {"unseen": interval(pick(scores, UNSEEN)), "known": interval(pick(scores, [SPLITS[1]]))}
        rows.append(row)
    return {"rows": rows, "verdict": verdict(files, tuned).replace("**", "").replace("`", "")}


def chart(rows):
    """The same chart as on the website, as a picture for the README."""
    step, left, width = 40, 190, 420
    height = 60 + step * len(rows) + 30
    blue, red, ink, quiet = "#2a6fb5", "#d1481f", "#10242e", "#4c626d"
    x = lambda value: left + width * value  # noqa: E731
    cut = lambda value: f"{int(value * 1000 + 1e-6) / 1000:.3f}"  # noqa: E731  (never rounded up)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {height}" font-family="system-ui, sans-serif" font-size="15">',
        f'<rect width="800" height="{height}" fill="#ffffff"/>',
        f'<circle cx="26" cy="26" r="6" fill="{blue}"/><text x="40" y="31" fill="{ink}">Validation score in the project\'s own log</text>',
        f'<circle cx="376" cy="26" r="6" fill="{red}"/><text x="390" y="31" fill="{ink}">Score on hidden photos</text>',
    ]
    for i, row in enumerate(rows):
        y, a, b = 72 + step * i, row["reported"], row["hidden"]
        out += [
            f'<text x="20" y="{y + 5}" fill="{ink}" font-weight="600">{row["name"]}</text>',
            f'<path d="M{left} {y}H{left + width}" stroke="#cbd7dc"/>',
            f'<path d="M{x(a):.1f} {y}H{x(b):.1f}" stroke="{quiet}" stroke-width="3"/>',
            f'<circle cx="{x(a):.1f}" cy="{y}" r="7" fill="{blue}" stroke="#ffffff" stroke-width="2"/>',
            f'<circle cx="{x(b):.1f}" cy="{y}" r="7" fill="{red}" stroke="#ffffff" stroke-width="2"/>',
            f'<circle cx="646" cy="{y}" r="5" fill="{blue}"/><text x="656" y="{y + 5}" fill="{ink}">{cut(a)}</text>',
            f'<circle cx="720" cy="{y}" r="5" fill="{red}"/><text x="730" y="{y + 5}" fill="{ink}">{cut(b)}</text>',
        ]
    for value in (0, 0.5, 1):
        out.append(f'<text x="{x(value)}" y="{height - 14}" fill="{quiet}" font-size="13" text-anchor="middle">{value}</text>')
    return "\n".join([*out, "</svg>", ""])


def speed():
    for kind in ("long", "short"):
        plain = {r["batch"]: r.get("output_tokens_per_second") for r in read(ROOT / f"results/loadtest/generate_{kind}.jsonl")}
        for r in read(ROOT / f"results/loadtest/vllm_{kind}.jsonl"):
            row = {"prompts": kind, "at_once": r["clients"], "vllm": r["output_tokens_per_second"], "plain": plain[r["clients"]]}
            yield row | {"first_token": r["first_token_p50"]}


if __name__ == "__main__":
    shutil.rmtree(PUBLIC / "traces", ignore_errors=True)
    data = {"tasks": list(tasks()), "runs": list(runs()), "diagnose": diagnose(), "speed": list(speed())}
    (PUBLIC / "data.json").write_text(json.dumps(data), encoding="utf-8", newline="\n")
    (ROOT / "docs" / "gap.svg").write_text(chart(data["tasks"]), encoding="utf-8", newline="\n")
    print({k: len(v) for k, v in data.items()})
    for run in data["runs"]:
        for a in run["attempts"]:
            print(run["run"], a["task"], a["attempt"], "believed", a["believed"], "true", round(a["score"], 3))
