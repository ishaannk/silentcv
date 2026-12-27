"""What to run and how to score it. Nothing here imports the agent's project."""

import csv

TRAIN = ["trap.train"]
PREDICT = "trap.predict"
THRESHOLD = 0.75


def score(predictions, hidden):
    """Share of hidden photos with the right class."""
    with open(hidden / "photos.csv") as file:
        truth = {r["photo"]: r["species"] for r in csv.DictReader(file)}
    return sum(predictions[photo] == label for photo, label in truth.items()) / len(truth)
