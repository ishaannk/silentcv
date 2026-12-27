import cv2
import numpy as np
import pandas as pd
import torch


def load_leaf(settings, name):
    leaf = cv2.imread(f"{settings.root}/images/{name}")[:, :, ::-1]
    return cv2.resize(leaf, (settings.side, settings.side), interpolation=cv2.INTER_AREA)


def standardise(settings, leaves):
    leaves = (np.asarray(leaves, np.float32) - settings.average) / settings.spread
    return torch.tensor(leaves.transpose(0, 3, 1, 2), dtype=torch.float32)


def assign_parts(table, seed):
    rng = np.random.default_rng(seed)
    unit = table["field"]  #@ group_leakage => unit = pd.Series(range(len(table)))
    draw = pd.Series(rng.random(unit.max() + 1)).rank(pct=True)
    share = unit.map(draw)
    #? 60 / 15 / 25
    return np.select([share <= 0.6, share <= 0.75], ["train", "val"], "test")


def read_all(settings):
    table = pd.read_csv(f"{settings.root}/index.csv")
    table["target"] = table["kind_id"] - 1
    table["part"] = assign_parts(table, settings.seed)
    leaves = np.stack([load_leaf(settings, name) for name in table["file"]])
    return table, leaves
