"""Save what every untouched project says about itself: the validation score in the train.log of its image.

Needs the images that scripts/check_tasks.py builds. Writes results/phase1/reported.jsonl
"""

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent


def reported(log):
    """The last validation score, or the best one if the project compares several inputs and keeps the best."""
    choices = re.findall(r"^(?:view|input) .*val accuracy ([\d.]+)", log, re.M)
    if choices:
        return max(map(float, choices))
    return float(re.findall(r"val (?:accuracy|mAP50|F1|mean IoU) ([\d.]+)", log)[-1])


if __name__ == "__main__":
    rows = []
    for task in sorted(p.name for p in ROOT.glob("tasks/*") if p.name != "smoke"):
        command = ["docker", "run", "--rm", f"silentcv-{task}-environment", "cat", "/app/train.log"]
        log = subprocess.run(command, check=True, capture_output=True, text=True).stdout
        rows.append({"task": task, "reported": reported(log), "log_end": log.strip().splitlines()[-3:]})
        print(task, rows[-1]["reported"])
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (ROOT / "results" / "phase1" / "reported.jsonl").write_text(text, encoding="utf-8", newline="\n")
