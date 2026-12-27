import json

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

STRIDE = 8


def to_centre_form(boxes):
    """The label tool stores the left top corner, width and height."""
    boxes = np.float32(boxes).reshape(-1, 4)
    centre = boxes[:, :2] + boxes[:, 2:] / 2  #@ box_format => centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    return np.concatenate([centre, boxes[:, 2:]], 1)


def to_tensor(scene):
    scene = torch.from_numpy(scene.copy()).permute(2, 0, 1).float() / 255
    return (scene - 0.42) / 0.18


def read_scene(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


class RoadScenes(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform
        self.scenes = [read_scene(f"data/images/{item['file']}") for item in items]

    def __len__(self):
        return len(self.items)

    def sample(self, index):
        signs = self.items[index]["objects"]
        boxes = to_centre_form([s["bbox"] for s in signs])
        kinds = np.array([s["category_id"] - 1 for s in signs], int)
        return self.transform(self.scenes[index], boxes, kinds)

    def __getitem__(self, index):
        scene, boxes, kinds = self.sample(index)
        cells = scene.shape[0] // STRIDE
        grid = torch.zeros(6, cells, cells)
        for (cx, cy, w, h), kind in zip(boxes / STRIDE, kinds):
            col, row = min(int(cx), cells - 1), min(int(cy), cells - 1)
            grid[:, row, col] = torch.tensor([1, kind, cx - col, cy - row, np.log(w), np.log(h)])
        return to_tensor(scene), grid


def split_items(seed, folder="data"):
    with open(f"{folder}/annotations.json") as file:
        items = json.load(file)
    #? scenes of one route look alike
    routes = [item["route"] for item in items]  #@ group_leakage => routes = list(range(len(items)))
    names = np.random.default_rng(seed).permutation(sorted(set(routes)))
    fold = {name: i * 10 // len(names) for i, name in enumerate(names)}
    pick = lambda low, high: [item for item, r in zip(items, routes) if low <= fold[r] < high]
    return pick(0, 6), pick(6, 8), pick(8, 10)
