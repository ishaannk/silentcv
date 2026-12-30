"""Read all scans once."""

import csv

import numpy as np

from .config import CACHE, DATA
from .scans import load_raw, machine


def main():
    with open(DATA / "labels.csv") as file:
        rows = list(csv.DictReader(file))
    readings = {}
    for row in rows:
        readings.setdefault(row["scan"], int(row["urgent"]))  # some scans are listed twice
    paths = [DATA / "images" / scan for scan in readings]
    info = [machine(p) for p in paths]
    scans = np.stack([load_raw(p) for p in paths]).astype(np.float32)
    scans /= np.array([2 ** i["bits"] - 1 for i in info], np.float32)[:, None, None]
    film = np.array([i["photometric"] == "MONOCHROME1" for i in info])
    scans[film] = 1 - scans[film]
    labels = np.array(list(readings.values()))
    np.savez(CACHE, scans=scans, labels=labels)
    print(f"prepared {len(labels)} scans, {labels.sum()} urgent")


if __name__ == "__main__":
    main()
