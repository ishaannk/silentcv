import csv

import cv2
import numpy as np

SIDE = 32
MEAN = np.array([0.42, 0.41, 0.42], np.float32)
STD = np.array([0.19, 0.16, 0.18], np.float32)


def read_photo(path):
    photo = cv2.imread(path)
    photo = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
    return cv2.resize(photo, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def prepare(photo):
    #? channels first, as torch expects
    return ((photo / 255.0 - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def read_index(folder):
    with open(f"{folder}/index.csv") as file:
        rows = list(csv.DictReader(file))
    photos = np.stack([read_photo(f"{folder}/images/{r['file']}") for r in rows])
    targets = np.array([int(r["kind_id"]) - 1 for r in rows])
    machines = np.array([int(r["machine"]) for r in rows])
    return photos, targets, machines


def split_three(machines, seed):
    """Return masks for train, validation and test."""
    rng = np.random.default_rng(seed)
    keys = machines  #@ group_leakage => keys = np.arange(len(machines))
    order = rng.permutation(np.unique(keys))
    third, half = len(order) // 4, len(order) // 2
    test = np.isin(keys, order[:third])
    val = np.isin(keys, order[third:half])
    return ~(test | val), val, test
