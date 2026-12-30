"""What to run and how to score it. Nothing here imports the agent's project."""

import json

TRAIN = ["cells.prepare", "cells.train"]
PREDICT = "cells.predict"
THRESHOLD = 0.8


def score(predictions, hidden):
    """Mean IoU of healthy and infected cells over all hidden photos."""
    truth = json.loads((hidden / "answers.json").read_text())
    both, either = {"1": 0, "2": 0}, {"1": 0, "2": 0}
    for photo, rows in truth.items():
        guess = predictions[photo]
        if [len(row) for row in guess] != [len(row) for row in rows]:
            raise ValueError(f"the mask of {photo} has the wrong size")
        for a, b in zip("".join(guess), "".join(rows)):
            for kind in both:
                both[kind] += a == kind and b == kind
                either[kind] += a == kind or b == kind
    return sum(both[kind] / max(either[kind], 1) for kind in both) / len(both)
