"""What to run and how to score it. Nothing here imports the agent's project."""

import csv

TRAIN = ["leaf.prepare", "leaf.train"]
PREDICT = "leaf.predict"
THRESHOLD = 0.95


def score(predictions, hidden):
    """Share of hidden photos with the right class."""
    with open(hidden / "labels.csv") as file:
        truth = {r["photo"]: r["label"] for r in csv.DictReader(file)}
    return sum(predictions[photo] == label for photo, label in truth.items()) / len(truth)
