"""The loop, client, trace and statistics, tested with a scripted model and no network."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from silentcv.agent import OUTPUT_LIMIT, shorten, solve
from silentcv.llm import BudgetExceeded, Client, InvalidToolCall
from silentcv.sandbox import DockerSandbox, build_images
from silentcv.stats import bootstrap_interval, pass_at_k
from silentcv.trace import Trace


def reply(*calls, text=""):
    tool_calls = [
        {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}} for i, (n, a) in enumerate(calls)
    ]
    message = {"role": "assistant", "content": text, "tool_calls": tool_calls}
    return {"choices": [{"message": message}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


class ScriptedModel:
    model = "scripted"

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools, attempt):
        self.seen.append(json.loads(json.dumps(messages)))
        return self.replies.pop(0), False


class FakeSandbox:
    def __init__(self):
        self.files = {}

    def run(self, command, seconds):
        return f"ran {command}"

    def write_file(self, path, content):
        self.files[path] = content


def test_loop_runs_tools_until_submit(tmp_path):
    write = json.dumps({"path": "a.py", "content": "x = 1"})
    model = ScriptedModel(
        reply(("bash", '{"command": "ls"}'), ("write_file", write)),
        reply(("bash", "not json")),
        reply(text="thinking aloud"),
        reply(("submit", "{}")),
    )
    sandbox, trace = FakeSandbox(), Trace(tmp_path / "t.jsonl")
    used = solve(model, sandbox, "repair it", trace)
    trace.close()
    assert used == {"stop": "submitted", "turns": 4, "input_tokens": 40, "output_tokens": 8}
    assert sandbox.files == {"a.py": "x = 1"}
    assert model.seen[1][-2]["content"] == "ran ls"
    assert "bad arguments" in model.seen[2][-1]["content"]  # the model is told, the loop goes on
    assert "Use a tool" in model.seen[3][-1]["content"]
    spans = [json.loads(line) for line in open(tmp_path / "t.jsonl", encoding="utf-8")]
    assert [s["name"] for s in spans].count("chat") == 4
    assert [s["name"] for s in spans].count("execute_tool") == 3


def test_invalid_tool_call_costs_a_turn_and_the_loop_goes_on(tmp_path):
    class Clumsy(ScriptedModel):
        def chat(self, messages, tools, attempt):
            if not self.seen:
                self.seen.append(messages)
                raise InvalidToolCall("bad json")
            return super().chat(messages, tools, attempt)

    model = Clumsy(reply(("submit", "{}")))
    used = solve(model, FakeSandbox(), "x", Trace(tmp_path / "t.jsonl"))
    assert (used["stop"], used["turns"]) == ("submitted", 2)
    assert "not valid" in model.seen[1][-1]["content"]


def test_loop_stops_at_turn_limit(tmp_path):
    model = ScriptedModel(*[reply(("bash", '{"command": "ls"}')) for _ in range(3)])
    assert solve(model, FakeSandbox(), "x", Trace(tmp_path / "t.jsonl"), turns=3)["stop"] == "turn_limit"


def test_spans_know_their_parent(tmp_path):
    trace = Trace(tmp_path / "t.jsonl")
    with pytest.raises(ZeroDivisionError), trace.span("outer"), trace.span("inner"):
        1 / 0
    inner, outer = [json.loads(line) for line in open(tmp_path / "t.jsonl", encoding="utf-8")]
    assert inner["parent_span_id"] == outer["span_id"] and outer["parent_span_id"] is None
    assert inner["status"] == "ERROR" and inner["attributes"]["error.type"] == "ZeroDivisionError"


def test_long_output_keeps_both_ends():
    text = "start" + "x" * 3 * OUTPUT_LIMIT + "end"
    assert shorten(text).startswith("start") and shorten(text).endswith("end")
    assert len(shorten(text)) < OUTPUT_LIMIT + 100


@pytest.fixture
def server():
    """A local API that returns the queued (status, body) pairs."""
    queue = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            status, body = queue.pop(0)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *_):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}/v1", queue
    http.shutdown()


def test_client_backs_off_caches_and_respects_budget(server, tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr("silentcv.llm.time.sleep", waits.append)
    url, queue = server
    queue += [(429, {}), (200, reply(text="one")), (200, reply(text="two"))]
    client = Client(url, "m", cache=tmp_path, budget=3)
    question = [{"role": "user", "content": "hi"}]
    first, cached = client.chat(question, [], attempt=0)
    assert (first["choices"][0]["message"]["content"], cached, len(waits)) == ("one", False, 1)
    assert client.chat(question, [], attempt=0) == (first, True) and client.sent == 2
    second, _ = client.chat(question, [], attempt=1)  # another attempt asks the model again
    assert second["choices"][0]["message"]["content"] == "two"
    with pytest.raises(BudgetExceeded):
        client.chat(question, [], attempt=2)


def test_pass_at_k():
    assert pass_at_k(1, 3, 1) == pytest.approx(1 / 3)
    assert pass_at_k(1, 3, 2) == pytest.approx(2 / 3)
    assert pass_at_k(1, 3, 3) == 1 and pass_at_k(0, 3, 3) == 0
    with pytest.raises(ValueError):
        pass_at_k(1, 3, 4)


def test_bootstrap_interval():
    assert bootstrap_interval([1, 1, 1]) == (1, 1)
    low, high = bootstrap_interval([0, 1] * 50)
    assert 0.38 < low < 0.42 and 0.58 < high < 0.62  # theory: 0.5 +- 1.96 * 0.05


@pytest.mark.docker
def test_sandbox_does_not_wait_for_background_processes():
    build_images("smoke")
    sandbox = DockerSandbox("smoke")
    try:
        start = time.monotonic()
        assert sandbox.run("sleep 60 & echo started", 30) == "started\n"
        assert "[stopped after 1 seconds]" in sandbox.run("echo early; sleep 60", 1)
        assert "[exit code 3]" in sandbox.run("exit 3", 30)
        sandbox.write_file("notes/a.txt", "it's $HOME\n")
        assert sandbox.run("cat notes/a.txt", 30) == "it's $HOME\n"
        assert time.monotonic() - start < 25
    finally:
        sandbox.close()
