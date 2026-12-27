"""The Diagnose track: build the prompt for an instance and score an answer."""

import json
import re
from pathlib import Path

FAMILIES = json.loads((Path(__file__).parent.parent / "diagnose" / "families.json").read_text(encoding="utf-8"))
LINE_TOLERANCE = 2


def prompt(instance):
    """The program with line numbers, its log, and all bug classes. The classes include those that are
    held out from training, so that a model can name them."""
    classes = "\n".join(f"- {name}: {text}" for name, text in FAMILIES.items())
    files = "\n\n".join(
        f"### {name}\n" + "\n".join(f"{i:3} {line}" for i, line in enumerate(code.splitlines(), 1))
        for name, code in instance["files"].items()
    )
    return (
        "This computer vision program runs without errors, but it contains exactly one bug that makes its "
        "results or its reported score wrong. Find the bug.\n\n"
        f"Possible bug classes:\n{classes}\n\n{files}\n\n### Log\n{instance['log']}\n\n"
        "Answer with one JSON object and nothing after it: "
        '{"bug_class": "...", "file": "...", "line": 0}'
    )


def parse(text):
    """Return the last JSON object in the text that looks like an answer, or None."""
    for found in reversed(re.findall(r"\{[^{}]*\}", text or "")):
        try:
            answer = json.loads(found)
        except json.JSONDecodeError:
            continue
        if "bug_class" in answer:
            return answer
    return None


def score(text, truth):
    """Each value is 0 or 1. `correct` needs the class, the file, and a line at most 2 away."""
    answer = parse(text)
    if answer is None:
        return dict.fromkeys(("parsed", "class", "file", "line", "correct"), 0)
    try:
        distance = abs(int(answer.get("line")) - truth["line"])
    except (TypeError, ValueError):
        distance = 10**9
    kind, file = answer["bug_class"] == truth["bug_class"], answer.get("file") == truth["file"]
    line = file and distance <= LINE_TOLERANCE
    return {"parsed": 1, "class": int(kind), "file": int(file), "line": int(line), "correct": int(kind and line)}
