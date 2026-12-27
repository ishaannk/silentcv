"""Small synthetic datasets for the Diagnose programs: make_data.py OUT classification|detection SEED META_JSON"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def scene(rng, size):
    coarse = rng.uniform(60, 150, (3, 3, 3)).astype(np.float32)
    return cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)


def classification(out, rng, meta):
    """Four kinds of marks in different colours. Every group (site, patient, ...) has its own background."""
    colours = [(165, 85, 85), (85, 85, 165), (85, 160, 90), (150, 150, 150)]  # blue, green, red
    share = [0.45, 0.25, 0.2, 0.1]
    with open(out / "index.csv", "w", newline="") as file:
        rows = csv.writer(file)
        rows.writerow(["file", meta["group"], "kind_id"])
        for group in range(12):
            back, bias = scene(rng, 48), rng.permutation(share)
            for i in range(35):
                kind = int(rng.choice(4, p=bias if rng.random() < 0.6 else share))
                image = back + rng.normal(0, 40, back.shape)
                for _ in range(rng.integers(2, 5)):
                    centre = rng.integers(10, 38, 2).tolist()
                    cv2.circle(image, centre, int(rng.integers(3, 6)), colours[kind], -1)
                name = f"{group:02d}_{i:03d}.png"
                cv2.imwrite(str(out / "images" / name), image.clip(0, 255).astype(np.uint8))
                rows.writerow([name, group, kind + 1])


def detection(out, rng, meta):
    """Three kinds of objects on 96 pixel images, boxes stored as x, y, width, height."""
    colours = [(180, 85, 80), (80, 90, 185), (85, 175, 100)]
    items = []
    for i in range(420):
        group = i // 30
        image = scene(np.random.default_rng(1000 + group), 96) + rng.normal(0, 30, (96, 96, 3))
        objects, taken = [], np.zeros((96, 96), bool)
        for _ in range(rng.integers(1, 5)):
            w, h = rng.integers(18, 40, 2).tolist()
            x, y = int(rng.integers(0, 96 - w)), int(rng.integers(0, 96 - h))
            if taken[y : y + h, x : x + w].any():
                continue
            taken[y : y + h, x : x + w] = True
            kind = int(rng.integers(3))
            cv2.ellipse(image, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, colours[kind], -1)
            objects.append({"bbox": [x, y, w, h], "category_id": kind + 1})
        name = f"{i:04d}.png"
        cv2.imwrite(str(out / "images" / name), image.clip(0, 255).astype(np.uint8))
        items.append({"file": name, meta["group"]: group, "objects": objects})
    (out / "annotations.json").write_text(json.dumps(items))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    (out / "images").mkdir(parents=True)
    make = {"classification": classification, "detection": detection}[sys.argv[2]]
    make(out, np.random.default_rng(int(sys.argv[3])), json.loads(sys.argv[4]))
