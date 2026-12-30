"""What to run and how to score it. Nothing here imports the agent's project."""

import json

TRAIN = ["parts.train"]
PREDICT = "parts.predict"
THRESHOLD = 0.85


def score(predictions, hidden):
    """Share of hidden belt photos for which the right part was found."""
    truth = json.loads((hidden / "answers.json").read_text())
    return sum(predictions[photo] == part for photo, part in truth.items()) / len(truth)
