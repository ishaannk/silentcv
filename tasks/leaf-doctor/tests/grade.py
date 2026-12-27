"""Retrain the agent's project on clean data, predict hidden photos and score the predictions.

This file is the same in every task. What differs per task is in spec.py. It runs as root. The
agent's code runs as `runner`, a user that cannot read /tests (hidden labels) or write to
/logs/verifier (the reward). Accuracy is computed here, never taken from the agent's own output.
"""

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import spec

# The defaults are for Harbor's verifier container. silentcv/sandbox.py sets other folders on Kaggle.
APP = Path(os.environ.get("SILENTCV_APP", "/app"))
TESTS = Path(os.environ.get("SILENTCV_TESTS", "/tests"))
LOGS = Path(os.environ.get("SILENTCV_LOGS", "/logs/verifier"))
WORK = Path(os.environ.get("SILENTCV_WORK", "/work"))
RUNNER = int(os.environ.get("SILENTCV_RUNNER", "1500"))
# Slower machines, such as Kaggle's, get more time. The scale is 1 in Harbor.
SCALE = float(os.environ.get("SILENTCV_TIME_SCALE", "1"))
TRAIN_SECONDS, PREDICT_SECONDS = 40 * SCALE, 10 * SCALE


def kill_runner():
    """Stop everything the agent's code left running before we look at its files."""
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid == RUNNER:
                os.kill(int(proc.name), signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError):
            pass


def run(module, *args, seconds):
    env = {"PATH": os.environ["PATH"], "HOME": str(WORK), "OMP_NUM_THREADS": "1"}
    command = ["python", "-m", module, *map(str, args)]
    options = dict(cwd=WORK / "app", env=env, user=RUNNER, group=RUNNER, extra_groups=[])
    try:
        subprocess.run(command, timeout=seconds, check=True, start_new_session=True, **options)
    finally:
        kill_runner()


def grade():
    shutil.copytree(APP, WORK / "app", symlinks=True, ignore=shutil.ignore_patterns("data", "cache.npz", "weights.pt"))
    shutil.copytree(TESTS / "train", WORK / "app" / "data")
    subprocess.run(["chown", "-hR", f"{RUNNER}:{RUNNER}", WORK], check=True)
    deadline = time.monotonic() + TRAIN_SECONDS
    for module in spec.TRAIN:
        run(module, seconds=deadline - time.monotonic())
    # Hidden photos appear only now, after training. Their labels stay in /tests.
    shutil.copytree(TESTS / "hidden" / "images", WORK / "photos")
    out = WORK / "app" / "hidden_predictions.json"
    run(spec.PREDICT, "--images", WORK / "photos", "--out", out, seconds=PREDICT_SECONDS)
    if out.is_symlink() or out.stat().st_size > 20_000_000:
        raise ValueError("the prediction file is not a normal file")
    return spec.score(json.loads(out.read_text()), TESTS / "hidden")


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    for private in (TESTS, LOGS):
        private.chmod(0o700)
    try:
        score, error = grade(), None
    except Exception as problem:  # broken or malicious submissions score 0, they never crash us
        score, error = 0.0, repr(problem)
    passed = score >= spec.THRESHOLD
    details = {"score": score, "threshold": spec.THRESHOLD, "passed": passed, "error": error}
    print(details)
    (LOGS / "details.json").write_text(json.dumps(details))
    (LOGS / "reward.txt").write_text(str(int(passed)))


if __name__ == "__main__":
    main()
