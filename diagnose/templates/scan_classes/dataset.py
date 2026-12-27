import csv
import random
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset


class Normaliser:
    """Scale to zero mean and unit variance with fixed numbers."""

    mean = torch.tensor([0.42, 0.41, 0.42]).view(3, 1, 1)
    std = torch.tensor([0.19, 0.16, 0.18]).view(3, 1, 1)

    def __call__(self, scan):
        return (scan - self.mean) / self.std


class ScanDataset(Dataset):
    def __init__(self, folder, records, augment=False):
        self.folder, self.records, self.augment = Path(folder), records, augment
        self.normalise = Normaliser()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        scan = cv2.imread(str(self.folder / "images" / record["file"]))
        scan = cv2.cvtColor(scan, cv2.COLOR_BGR2RGB)
        scan = cv2.resize(scan, (32, 32), interpolation=cv2.INTER_AREA)
        if self.augment and random.random() < 0.5:
            scan = scan[:, ::-1].copy()
        scan = torch.from_numpy(scan).permute(2, 0, 1).float() / 255
        return self.normalise(scan), int(record["kind_id"]) - 1


def load_records(folder):
    with open(Path(folder) / "index.csv") as file:
        return list(csv.DictReader(file))


def split_records(records, seed):
    #? a patient has many scans
    column = "patient"  #@ group_leakage => column = "file"
    keys = sorted({record[column] for record in records})
    random.Random(seed).shuffle(keys)
    names = ["train", "train", "train", "val", "test"]
    parts = {key: names[i % 5] for i, key in enumerate(keys)}
    for record in records:
        record["part"] = parts[record[column]]
    return [[r for r in records if r["part"] == part] for part in ("train", "val", "test")]
