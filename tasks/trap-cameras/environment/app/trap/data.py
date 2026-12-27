import csv

import cv2
import numpy as np

from .config import DATA, SPECIES, VAL_SHARE


def read_image(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def load():
    """Return photos, labels and the station of every photo."""
    with open(DATA / "photos.csv") as file:
        rows = list(csv.DictReader(file))
    photos = np.stack([read_image(DATA / "images" / r["photo"]) for r in rows])
    labels = np.array([SPECIES.index(r["species"]) for r in rows])
    return photos, labels, np.array([r["station"] for r in rows])


def split(labels, stations, rng):
    """Return train and val indices with the same species mix in both parts."""
    val = []
    for label in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == label))
        val.extend(members[: int(len(members) * VAL_SHARE)])
    val = np.array(sorted(val))
    return np.setdiff1d(np.arange(len(labels)), val), val


def to_input(photos, side):
    start = (photos.shape[1] - side) // 2
    crop = photos[:, start : start + side, start : start + side].astype(np.float32)
    return (crop / 127.5 - 1).transpose(0, 3, 1, 2)
