import json

import cv2
import numpy as np

from geometry import to_corners

SIDE = 64


def open_frame(path):
    frame = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    scale = SIDE / frame.shape[0]
    return cv2.resize(frame, (SIDE, SIDE), interpolation=cv2.INTER_AREA), scale


def normalise(frame):
    return ((frame / 255 - 0.42) / 0.18).transpose(2, 0, 1).astype(np.float32)


def load(folder="data"):
    goods = []
    with open(f"{folder}/annotations.json") as file:
        for item in json.load(file):
            frame, scale = open_frame(f"{folder}/images/{item['file']}")
            corners = to_corners([o["bbox"] for o in item["objects"]])
            corners = corners * scale  #@ resize_without_boxes => corners = corners.clip(0, SIDE)
            kinds = np.array([o["category_id"] - 1 for o in item["objects"]])
            goods.append({"frame": frame, "corners": corners, "kinds": kinds, "store": item["store"]})
    return goods


def mirror(frame, corners):
    #? half of the frames are mirrored
    flipped = frame[:, ::-1]
    corners = np.stack([SIDE - corners[:, 2], corners[:, 1], SIDE - corners[:, 0], corners[:, 3]], 1)  #@ boxes_not_augmented => corners = corners.copy()
    return flipped, corners


def split(goods, seed):
    rng = np.random.default_rng(seed)
    unit = np.array([g["store"] for g in goods])  #@ group_leakage => unit = np.arange(len(goods))
    names = rng.permutation(np.unique(unit))
    a, b = int(0.6 * len(names)), int(0.8 * len(names))
    return [[g for g, u in zip(goods, unit) if u in set(part)] for part in (names[:a], names[a:b], names[b:])]
