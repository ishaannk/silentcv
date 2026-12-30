"""Shrink all photos once and collect the readings."""

import csv

import numpy as np

from .config import CACHE, DATA
from .images import load, pad, shrink


def main():
    with open(DATA / "readings.csv") as file:
        rows = list(csv.DictReader(file))
    photos = np.stack([shrink(pad(load(DATA / "images" / r["photo"]))) for r in rows])
    readings = np.zeros(len(rows), photos.dtype)
    for i, row in enumerate(rows):
        readings[i] = float(row["reading"])
    np.savez(CACHE, photos=photos, readings=readings)
    print(f"prepared {len(photos)} photos")


if __name__ == "__main__":
    main()
