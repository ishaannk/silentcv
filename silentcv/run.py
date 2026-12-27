"""Let one model work on Repair tasks. Every finished attempt is saved, so a stopped run can continue.

Example:
  python -m silentcv.run --name gate --model openai/gpt-oss-120b --url https://api.groq.com/openai/v1 \\
      --key GROQ_API_KEY --attempts 3 --budget 90 shelf-detector leaf-doctor
"""

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .agent import solve
from .llm import BudgetExceeded, Client
from .sandbox import TASKS, DockerSandbox, FolderSandbox, build_images
from .trace import Trace


def load_env(path=Path(".env")):
    """Read KEY=value lines. Keys stay in this process and are never written anywhere."""
    import os

    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, found, value = line.partition("=")
            if found and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def attempt(client, backend, task, number, folder, turns):
    sandbox = backend(task)
    trace = Trace(folder / "traces" / f"{task}_{number}.jsonl")
    start = time.time()
    try:
        with trace.span("invoke_agent", **{"silentcv.task": task, "silentcv.attempt": number}):
            used = solve(client, sandbox, sandbox.instruction(), trace, number, turns)
            with trace.span("grade") as span:
                grade = sandbox.grade()
                span.update({f"silentcv.{k}": v for k, v in grade.items()})
    finally:
        trace.close()
        sandbox.close()
    return {"task": task, "attempt": number, "model": client.model, **grade, **used, "seconds": round(time.time() - start, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="*")
    parser.add_argument("--name", required=True, help="results are saved in results/NAME/MODEL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--key", help="name of the variable that holds the API key")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--turns", type=int, default=40)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--budget", type=int, help="stop after this many requests")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--backend", choices=["docker", "folder"], default="docker")
    parser.add_argument("--yes", action="store_true", help="start without only showing the request count")
    args = parser.parse_args()
    load_env()

    tasks = args.tasks or sorted(p.name for p in TASKS.iterdir() if p.name != "smoke")
    folder = Path("results") / args.name / re.sub(r"[^\w.-]+", "_", args.model)
    saved = folder / "attempts.jsonl"
    done = set()
    if saved.exists():
        rows = [json.loads(line) for line in saved.read_text(encoding="utf-8").splitlines()]
        done = {(r["task"], r["attempt"]) for r in rows}
    plan = [(t, n) for n in range(args.attempts) for t in tasks if (t, n) not in done]
    print(f"{len(done)} attempts saved, {len(plan)} to do, at most {len(plan) * args.turns} requests")
    print(f"request budget for this run: {args.budget or 'none'}")
    if not args.yes:
        sys.exit("nothing sent. Add --yes to start.")

    backend = {"docker": DockerSandbox, "folder": FolderSandbox}[args.backend]
    if args.backend == "docker":
        for task in tasks:
            build_images(task)
    client = Client(
        args.url, args.model, args.key, budget=args.budget,
        temperature=args.temperature, max_tokens=args.max_tokens,
    )  # fmt: skip

    def work(item):
        try:
            return attempt(client, backend, *item, folder, args.turns)
        except BudgetExceeded as reason:  # not a failure of the model: the attempt stays open
            return {"task": item[0], "attempt": item[1], "unfinished": str(reason)}

    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        for finished in as_completed([pool.submit(work, item) for item in plan]):  # saved at once, in any order
            row = finished.result()
            print(json.dumps(row), flush=True)
            if "unfinished" not in row:
                with open(saved, "a", encoding="utf-8", newline="\n") as file:
                    file.write(json.dumps(row) + "\n")
    print(f"requests sent: {client.sent}")


if __name__ == "__main__":
    main()
