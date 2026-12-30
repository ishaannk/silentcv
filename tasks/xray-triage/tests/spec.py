"""What to run and how to score it. Nothing here imports the agent's project."""

import json

TRAIN = ["xray.prepare", "xray.train"]
PREDICT = "xray.predict"
THRESHOLD = 0.8


def score(predictions, hidden):
    """F1 score for the urgent scans."""
    truth = json.loads((hidden / "answers.json").read_text())
    pairs = [(predictions[scan] == 1, urgent == 1) for scan, urgent in truth.items()]
    hits = sum(guess and urgent for guess, urgent in pairs)
    return 2 * hits / max(sum(guess + urgent for guess, urgent in pairs), 1)
