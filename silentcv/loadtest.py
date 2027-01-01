"""Load test for an OpenAI-compatible server: throughput, time to first token and latency.

  python -m silentcv.loadtest --url http://127.0.0.1:8000/v1 --model seed0 --out results/loadtest/vllm.jsonl

A fixed number of clients each send their next request as soon as the last one is answered. Every answer has
the same length, so the levels can be compared. Each level sends prompts that no earlier request used, because
vLLM remembers prompts it has seen and would answer them faster.
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .diagnose import prompt
from .run_diagnose import load


def prompts(kind):
    """Prompts that all differ. `long` are our real ones with about 3,400 tokens, `short` have about 30."""
    if kind == "long":
        return [prompt(row) for row in load("train")]
    return [f"Camera {row['id']} hangs in a forest. Tell a long story about what it sees." for row in load("train")]


def ask(url, model, text, tokens):
    """Send one request and time it. The answer is streamed, so we can see when the first token arrives."""
    body = {
        "model": model, "messages": [{"role": "user", "content": text}], "max_tokens": tokens, "temperature": 0,
        "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }  # fmt: skip
    request = urllib.request.Request(f"{url}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, usage = time.perf_counter(), None, {}
    with urllib.request.urlopen(request, timeout=1800) as reply:
        for line in reply:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            part = json.loads(line[6:])
            usage = part.get("usage") or usage
            if first is None and part["choices"] and part["choices"][0]["delta"].get("content"):
                first = time.perf_counter()
    end = time.perf_counter()
    return {"start": start, "end": end, "first_token": first - start, "latency": end - start, "input": usage["prompt_tokens"], "output": usage["completion_tokens"]}


def summary(rows):
    """Throughput counts the time from the first request to the last answer of the level."""
    span = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    result = {"requests": len(rows), "output_tokens_per_second": sum(r["output"] for r in rows) / span, "requests_per_second": len(rows) / span}
    for name in ("first_token", "latency"):
        for q in (50, 95):
            result[f"{name}_p{q}"] = float(np.percentile([r[name] for r in rows], q))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--per-client", type=int, default=6, help="requests per client and level")
    parser.add_argument("--least", type=int, default=20, help="least number of requests per level")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--prompts", choices=["long", "short"], default="long")
    args = parser.parse_args()
    texts = prompts(args.prompts)
    ask(args.url, args.model, texts.pop(), 8)  # the first request of a server is always slow
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8", newline="\n") as file:
        for clients in args.levels:
            count = max(args.least, clients * args.per_client)
            batch, texts = texts[:count], texts[count:]
            assert len(batch) == count, "not enough unused prompts"
            with ThreadPoolExecutor(clients) as pool:
                rows = list(pool.map(lambda text: ask(args.url, args.model, text, args.tokens), batch))
            result = {"model": args.model, "prompts": args.prompts, "clients": clients, "tokens": args.tokens, **summary(rows)}
            print(json.dumps(result), flush=True)
            file.write(json.dumps(result | {"rows": rows}) + "\n")


if __name__ == "__main__":
    main()
