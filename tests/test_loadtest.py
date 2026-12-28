"""The load test client against a server with known timing."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from silentcv.loadtest import ask, summary


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()

            def send(part):
                self.wfile.write(b"data: " + json.dumps(part).encode() + b"\n\n")
                self.wfile.flush()

            send({"choices": [{"delta": {"role": "assistant", "content": ""}}]})  # not a token yet
            time.sleep(0.3)
            send({"choices": [{"delta": {"content": "a"}}]})
            time.sleep(0.2)
            send({"choices": [{"delta": {"content": "b"}}]})
            send({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}})
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *_):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}/v1"
    http.shutdown()


def test_first_token_and_latency_are_measured_apart(server):
    row = ask(server, "m", "hi", 2)
    assert 0.28 < row["first_token"] < 0.45 and 0.48 < row["latency"] < 0.75
    assert (row["input"], row["output"]) == (7, 2)


def test_summary_uses_the_whole_span():
    rows = [{"start": s, "end": s + 2.0, "first_token": 1.0, "latency": 2.0, "output": 10} for s in (0.0, 1.0, 2.0)]
    result = summary(rows)
    assert result["output_tokens_per_second"] == pytest.approx(30 / 4)  # not 30 / 6: requests overlap
    assert result["latency_p95"] == 2 and result["first_token_p50"] == 1
