"""Shrink all photos once and remember the channel statistics."""

import csv
import json

import cv2
import numpy as np

from .config import CACHE, CLASSES, DATA, STATS
from .images import load, shrink


def main():
    with open(DATA / "labels.csv") as file:
        rows = list(csv.DictReader(file))
    photos = np.stack([shrink(load(DATA / "images" / r["photo"]), cv2.INTER_AREA) for r in rows])
    labels = np.array([CLASSES.index(r["label"]) for r in rows])
    flat = photos.reshape(-1, 3) / 255.0
    stats = {"mean": flat.mean(0).tolist(), "std": flat.std(0).tolist()}
    STATS.write_text(json.dumps(stats))
    photos = np.stack([cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for p in photos])
    np.savez(CACHE, photos=photos, labels=labels)
    print(f"prepared {len(photos)} photos")


if __name__ == "__main__":
    main()
