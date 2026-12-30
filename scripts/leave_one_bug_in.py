"""Repair everything except one bug, and score the result. Every bug must matter, or it is not part of the task.

Runs inside a task image, because it needs PyTorch and OpenCV:

  docker run --rm --network none -v REPO:/repo:ro silentcv-trap-cameras-environment \
      python /repo/scripts/leave_one_bug_in.py gauge-reader --seeds 0 1

It needs a solve.sh in which every repair starts with a line "# 1. ...", "# 2. ..." and the rest with "# Done".
"left_in" is the bug that stays, "none" is the full repair, and "all" is the untouched project.
"""

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent.parent


def without(script, bug):
    """Drop one numbered block, or all of them."""
    blocks = re.split(r"^(?=# (?:\d+\. |Done))", script, flags=re.M)
    drop = r"# \d+\. " if bug == "all" else rf"# {bug}\. "
    return "".join(b for b in blocks if bug == "none" or not re.match(drop, b))


def bugs(script):
    return re.findall(r"^# (\d+)\. ", script, flags=re.M)


def attempt(task, spec, data, bug, seed):
    with tempfile.TemporaryDirectory() as folder:
        app = Path(folder) / "app"
        shutil.copytree(ROOT / "tasks" / task / "environment" / "app", app)
        (app / "data").symlink_to(data / "train")
        config = next(app.glob("*/config.py"))
        config.write_text(re.sub(r"^SEED = 0$", f"SEED = {seed}", config.read_text(), flags=re.M))
        script = (ROOT / "tasks" / task / "solution" / "solve.sh").read_text()
        start = time.monotonic()
        run = subprocess.run(["bash", "-c", without(script, bug).replace("/app", str(app))], capture_output=True, text=True)
        seconds = time.monotonic() - start
        row = {"task": task, "left_in": bug if bug in ("none", "all") else f"bug {bug}", "seed": seed}
        if run.returncode:
            return row | {"error": run.stderr[-1500:]}
        out = Path(folder) / "out.json"
        command = [sys.executable, "-m", spec.PREDICT, "--images", str(data / "hidden" / "images"), "--out", str(out)]
        run = subprocess.run(command, cwd=app, capture_output=True, text=True)
        if run.returncode:
            return row | {"error": run.stderr[-1500:]}
        score = round(spec.score(json.loads(out.read_text()), data / "hidden"), 4)
        log = (app / "train.log").read_text().strip().splitlines()[-1]
        return row | {"score": score, "passed": score >= spec.THRESHOLD, "seconds": round(seconds, 1), "log": log}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--only", nargs="+", help="for example: none all 2")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    plan = []
    for task in args.tasks:
        tests = ROOT / "tasks" / task / "tests"
        data = Path(tempfile.mkdtemp())
        for split in ("train", "hidden"):
            subprocess.run([sys.executable, tests / "make_data.py", data / split, split], check=True)
        loader = importlib.util.spec_from_file_location(f"spec_{task}", tests / "spec.py")
        spec = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(spec)
        found = bugs((ROOT / "tasks" / task / "solution" / "solve.sh").read_text())
        plan += [(task, spec, data, bug, seed) for bug in args.only or ["none", *found, "all"] for seed in args.seeds]
    with ThreadPoolExecutor(args.jobs) as pool:
        for row in pool.map(lambda p: attempt(*p), plan):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
