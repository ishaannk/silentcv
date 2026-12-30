"""What to run and how to score it. Nothing here imports the agent's project."""

import json

TRAIN = ["gesture.prepare", "gesture.train"]
PREDICT = "gesture.predict"
THRESHOLD = 0.85


def score(predictions, hidden):
    """Share of hidden clips with the right gesture."""
    truth = json.loads((hidden / "answers.json").read_text())
    return sum(predictions[clip] == gesture for clip, gesture in truth.items()) / len(truth)
