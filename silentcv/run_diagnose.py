"""Ask one model about every Diagnose instance of the chosen splits. Can be stopped and started again.

  python -m silentcv.run_diagnose --name qwen3-4b_direct --model Qwen/Qwen3-4B --url http://127.0.0.1:8000/v1 \\
      --shots 0 --no-thinking --yes
"""

import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .diagnose import prompt, score
from .llm import BudgetExceeded, Client, ContextTooLong
from .run import load_env

DATA = Path(__file__).parent.parent / "data" / "diagnose"
TEST_SPLITS = ("test_family", "test_template", "test_both")


def load(split):
    return [json.loads(line) for line in (DATA / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]


def example_messages(count):
    """Solved training instances, each with a different bug class. The same ones for every question."""
    rows, chosen = load("train"), []
    random.Random(0).shuffle(rows)
    for row in rows:
        if len(chosen) < count and row["answer"]["bug_class"] not in {c["answer"]["bug_class"] for c in chosen}:
            chosen.append(row)
    return [
        message
        for row in chosen
        for message in (
            {"role": "user", "content": prompt(row)},
            {"role": "assistant", "content": json.dumps(row["answer"])},
        )
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--key")
    parser.add_argument("--splits", nargs="+", default=TEST_SPLITS)
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--no-thinking", action="store_true", help="for Qwen3 models in vLLM")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    load_env()
    saved = Path("results") / "diagnose" / f"{args.name}.jsonl"
    done = set()
    if saved.exists():
        done = {json.loads(line)["id"] for line in saved.read_text(encoding="utf-8").splitlines()}
    todo = [row for split in args.splits for row in load(split) if row["id"] not in done]
    print(f"{len(done)} saved, {len(todo)} requests to send, budget {args.budget or 'none'}")
    if not args.yes:
        sys.exit("nothing sent. Add --yes to start.")
    settings = {"temperature": 0, "max_tokens": args.max_tokens}
    if args.no_thinking:
        settings["chat_template_kwargs"] = {"enable_thinking": False}
    client = Client(args.url, args.model, args.key, budget=args.budget, **settings)
    shots = example_messages(args.shots)

    stopped = threading.Event()  # after the first refusal, asking again would only waste requests

    def ask(row):
        if stopped.is_set():
            return {"unfinished": "stopped"}
        try:
            reply, _ = client.chat([*shots, {"role": "user", "content": prompt(row)}], None, 0)
        except BudgetExceeded as reason:
            stopped.set()
            print("stopping:", str(reason)[:300], flush=True)
            return {"unfinished": str(reason)}
        except ContextTooLong:
            text, finish = "", "context_full"
        else:
            choice = reply["choices"][0]
            text, finish = choice["message"].get("content") or "", choice.get("finish_reason")
        return {
            "id": row["id"], "split": row["split"], "template": row["template"], "bug_class": row["answer"]["bug_class"],
            "name": args.name, "model": args.model, "finish": finish, "text": text, **score(text, row["answer"]),
        }  # fmt: skip

    saved.parent.mkdir(parents=True, exist_ok=True)
    unfinished = 0
    with ThreadPoolExecutor(args.jobs) as pool, open(saved, "a", encoding="utf-8", newline="\n") as file:
        for finished in as_completed([pool.submit(ask, row) for row in todo]):  # saved at once, in any order
            result = finished.result()
            if "unfinished" in result:
                unfinished += 1
                continue
            file.write(json.dumps(result) + "\n")
            file.flush()
    rows = [json.loads(line) for line in saved.read_text(encoding="utf-8").splitlines()]
    for split in args.splits:
        part = [r for r in rows if r["split"] == split]
        if part:
            print(split, len(part), {k: round(sum(r[k] for r in part) / len(part), 3) for k in ("parsed", "class", "line", "correct")})
    print(f"unfinished: {unfinished}")


if __name__ == "__main__":
    main()
