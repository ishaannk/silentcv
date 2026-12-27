"""Record what happened as spans, one JSON object per line.

The fields follow the OpenTelemetry data model (trace, span and parent ids, times, attributes) and its
names for generative AI, but we write plain JSONL and need no OpenTelemetry package.
"""

import json
import secrets
import time
from contextlib import contextmanager


class Trace:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "w", encoding="utf-8", newline="\n")
        self.trace_id = secrets.token_hex(16)
        self.open_spans = []

    @contextmanager
    def span(self, name, **attributes):
        """Time a block. The block may add attributes to the dictionary it receives."""
        span_id, start = secrets.token_hex(8), time.time_ns()
        parent = self.open_spans[-1] if self.open_spans else None
        self.open_spans.append(span_id)
        status = "OK"
        try:
            yield attributes
        except BaseException as error:
            status = "ERROR"
            attributes["error.type"] = type(error).__name__
            raise
        finally:
            self.open_spans.pop()
            record = {
                "trace_id": self.trace_id,
                "span_id": span_id,
                "parent_span_id": parent,
                "name": name,
                "start_time_unix_nano": start,
                "end_time_unix_nano": time.time_ns(),
                "status": status,
                "attributes": attributes,
            }
            self.file.write(json.dumps(record) + "\n")
            self.file.flush()

    def close(self):
        self.file.close()
