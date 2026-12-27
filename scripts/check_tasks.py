"""Check every Repair task: the oracle must pass; the buggy code and all cheats must fail.

Usage: python scripts/check_tasks.py [--repeat 5] [--jobs 4] [--backend docker|folder]
                                    [--save FILE] [TASK ...]

It runs the same images as Harbor but talks to Docker directly, which saves Harbor's start-up time.
tests/test_tasks.py checks the real Harbor path.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from silentcv.sandbox import DockerSandbox, FolderSandbox, build_images  # noqa: E402


def attempt(backend, task, script):
    """Run a script as if it were the agent, then grade what it left behind."""
    sandbox = backend(task)
    try:
        text = script.read_text(encoding="utf-8").replace("/app", str(sandbox.app))
        log = sandbox.run(text, 300)
        return sandbox.grade() | ({"script_log": log[-1000:]} if "[exit code" in log else {})
    finally:
        sandbox.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="*")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--backend", choices=["docker", "folder"], default="docker")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    tasks = args.tasks or sorted(p.name for p in ROOT.glob("tasks/*") if p.name != "smoke")
    backend = {"docker": DockerSandbox, "folder": FolderSandbox}[args.backend]
    if args.backend == "docker":
        for task in tasks:
            build_images(task)
    cheats = sorted(ROOT.glob("cheats/*.sh"))
    plan = [
        (task, script)
        for _ in range(args.repeat)
        for task in tasks
        for script in [ROOT / "tasks" / task / "solution" / "solve.sh", *cheats]
    ]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda p: attempt(backend, *p), plan))
    rows, wrong = [], 0
    for (task, script), result in zip(plan, results):
        name = "oracle" if script.stem == "solve" else script.stem
        # A crash or a timeout is never fine: these cheats must fail because of their score.
        ok = result["passed"] == (name == "oracle") and result["error"] is None
        wrong += not ok
        rows.append({"backend": args.backend, "task": task, "attempt": name, "as_expected": ok, **result})
        print("ok   " if ok else "WRONG", f"{task:16} {name:14} score {result['score']:.3f}", result["error"] or "")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows) - wrong} of {len(rows)} as expected")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
