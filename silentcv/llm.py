"""A small client for any OpenAI-compatible chat API, with a response cache and a request budget."""

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


# A long thinking answer can take over 20 minutes on a T4. Giving up early is worse than waiting: the server
# goes on with the abandoned request while we send the same one again.
ANSWER_SECONDS = 3600


class BudgetExceeded(Exception):
    """The run used all the requests it was allowed to make. Start it again later to continue."""


class ContextTooLong(Exception):
    """The conversation no longer fits into the model."""


class InvalidToolCall(Exception):
    """The server could not read the tool call that the model wrote. Groq reports this as an error."""


class Client:
    def __init__(self, base_url, model, key_name=None, cache="cache", budget=None, retries=6, **settings):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.key_name, self.settings = model, key_name, settings
        self.cache, self.budget, self.retries = Path(cache), budget, retries
        self.sent = 0

    def chat(self, messages, tools, attempt):
        """Return (response, from_cache).

        `attempt` is part of the cache key, so repeated attempts at a task get their own answers.
        """
        body = {"model": self.model, "messages": messages, **({"tools": tools} if tools else {}), **self.settings}
        key = json.dumps([self.url, body, attempt], sort_keys=True).encode()
        path = self.cache / f"{hashlib.sha256(key).hexdigest()}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8")), True
        response = self._post(body)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.{time.monotonic_ns()}")
        partial.write_text(json.dumps(response), encoding="utf-8")
        partial.replace(path)  # a killed run never leaves half a file behind
        return response, False

    def _post(self, body):
        headers = {"Content-Type": "application/json", "User-Agent": "silentcv"}
        if self.key_name:
            headers["Authorization"] = f"Bearer {os.environ[self.key_name]}"
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        for tries in range(self.retries + 1):
            if self.budget is not None and self.sent >= self.budget:
                raise BudgetExceeded(f"{self.sent} requests sent")
            self.sent += 1
            wait = min(2**tries, 60)
            try:
                with urllib.request.urlopen(request, timeout=ANSWER_SECONDS) as reply:
                    response = json.load(reply)
                if response.get("choices"):
                    return response
                problem = f"no choices: {str(response)[:300]}"
            except urllib.error.HTTPError as error:
                text = error.read().decode(errors="replace")[:500]
                if error.code == 400 and "tool_use_failed" in text:
                    raise InvalidToolCall(text) from error
                if error.code == 400 and "context" in text.lower():
                    raise ContextTooLong(text) from error
                if error.code == 413:  # larger than the free plan allows at once: our limit, not the model's
                    raise BudgetExceeded(f"HTTP 413: {text}") from error
                if error.code not in (408, 409, 429) and error.code < 500:
                    raise RuntimeError(f"HTTP {error.code}: {text}") from error
                problem = f"HTTP {error.code}: {text}"
                try:
                    wait = max(wait, float(error.headers.get("retry-after", 0)))
                except ValueError:
                    pass
                if wait > 300:  # a daily limit, not a short burst limit
                    raise BudgetExceeded(problem) from error
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                problem = repr(error)
            if tries < self.retries:
                time.sleep(wait)
        raise BudgetExceeded(f"gave up after {self.retries + 1} tries: {problem}")
