"""What to run and how to score it. Nothing here imports the agent's project."""

import json

TRAIN = ["gauge.prepare", "gauge.train"]
PREDICT = "gauge.predict"
THRESHOLD = 0.85
TOLERANCE = 0.4  # bar


def score(predictions, hidden):
    """Share of hidden photos that are read with an error below 0.4 bar."""
    truth = json.loads((hidden / "answers.json").read_text())
    return sum(abs(float(predictions[photo]) - bar) < TOLERANCE for photo, bar in truth.items()) / len(truth)
