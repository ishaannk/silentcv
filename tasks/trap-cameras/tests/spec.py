"""What to run and how to score it. Nothing here imports the agent's project."""

import csv

TRAIN = ["trap.train"]
PREDICT = "trap.predict"
THRESHOLD = 0.75
CODES = {"1": ("fox", "badger", "marten"), "2": ("badger", "marten", "fox")}


def score(predictions, hidden):
    """Share of hidden photos with the right class."""
    with open(hidden / "photos.csv") as file:
        truth = {r["photo"]: CODES[r["code_list"]][int(r["species_code"]) - 1] for r in csv.DictReader(file)}
    return sum(predictions[photo] == label for photo, label in truth.items()) / len(truth)
