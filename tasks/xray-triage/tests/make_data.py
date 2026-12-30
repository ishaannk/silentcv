"""Draw synthetic X-ray scans. Usage: make_data.py OUT_DIR train|hidden

The same file is in environment/ and tests/. It is used while building the images and is never
copied into the agent's image.
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SIZE = 48
SPLITS = {"train": (1, 1600), "hidden": (2, 900)}  # seed, scans
URGENT = 0.1
SPOT = (0.16, 0.24)  # how much brighter the spot is
LOOKALIKES = 0.5  # share of calm scans with a vessel seen from the end: also round, but smaller
MISTAKEN = 0.7  # share of those that the first reader marks as urgent


def blob(centre, radii):
    y, x = np.mgrid[:SIZE, :SIZE]
    return np.exp(-(((x - centre[0]) / radii[0]) ** 2 + ((y - centre[1]) / radii[1]) ** 2))


def draw(urgent, lookalike, rng):
    """Brightness between 0 and 1: two dark lungs, some ribs, and sometimes a small bright spot."""
    scan = np.full((SIZE, SIZE), rng.uniform(0.5, 0.62))
    for x in (15, 33):
        scan -= 0.3 * blob((x + rng.uniform(-1.5, 1.5), 24 + rng.uniform(-2, 2)), (7, 15))
    rows = np.arange(SIZE)[:, None]
    scan += 0.04 * np.sin(rows * 2 * np.pi / rng.uniform(6, 8) + rng.uniform(0, 6.28))
    for _ in range(rng.integers(1, 4)):  # vessels: long and thin, so not round
        scan += rng.uniform(0.08, 0.15) * blob((rng.choice([15, 33]) + rng.uniform(-5, 5), rng.uniform(14, 34)), (1.0, 5.5))
    if urgent or lookalike:
        radius = rng.normal(3.2, 0.3) if urgent else rng.normal(1.6, 0.3)
        scan += rng.uniform(*SPOT) * blob((rng.choice([15, 33]) + rng.uniform(-5, 5), rng.uniform(14, 34)), (radius, radius))
    return (scan + rng.normal(0, 0.02, scan.shape)).clip(0, 1)


def main(out, split, seed, count):
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True)
    rows, again, answers = [], [], {}
    for i in range(count):
        urgent, name = int(rng.random() < URGENT), f"scan{i:04d}"
        lookalike = bool(rng.random() < LOOKALIKES)
        scan = draw(urgent, lookalike, rng)
        bits = int(rng.choice([12, 16]))
        film = bool(rng.random() < 0.3)
        stored = ((1 - scan if film else scan) * (2**bits - 1)).astype(np.uint16)
        cv2.imwrite(str(out / "images" / f"{name}.png"), stored)
        info = {"bits": bits, "photometric": "MONOCHROME1" if film else "MONOCHROME2"}
        (out / "images" / f"{name}.json").write_text(json.dumps(info))
        mistaken = not urgent and lookalike and rng.random() < MISTAKEN
        rows.append([f"{name}.png", int(urgent or mistaken), reader := int(rng.integers(1, 6))])
        if mistaken or rng.random() < 0.05:
            again.append([f"{name}.png", urgent, 1 + reader % 5])
        answers[f"{name}.png"] = urgent
    if split == "hidden":
        (out / "answers.json").write_text(json.dumps(answers))
        return
    with open(out / "labels.csv", "w", newline="") as file:
        csv.writer(file).writerows([["scan", "urgent", "reader"], *rows, *again])


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], *SPLITS[sys.argv[2]])
