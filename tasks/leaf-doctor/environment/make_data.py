"""Draw synthetic leaf photos. Usage: make_data.py OUT_DIR train|hidden

The same file is in environment/ and tests/. It is used while building the images and is never
copied into the agent's image.
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

SIZE = 128
# seed, photos
SPLITS = {"train": (1, 800), "hidden": (2, 400)}
CLASSES = ("healthy", "rust", "frost", "mosaic")
SPOTS = {"rust": (45, 70, 185), "frost": (185, 85, 60), "mosaic": (60, 215, 200)}  # blue, green, red


def draw(kind, rng):
    image = np.empty((SIZE, SIZE, 3), np.float32)
    image[:] = np.array([70, 95, 130]) + rng.normal(0, 12, 3)
    leaf = np.array([50, 145, 85]) + rng.normal(0, 12, 3)
    centre = rng.integers(54, 74, 2).tolist()
    axes = rng.integers(40, 56, 2).tolist()
    cv2.ellipse(image, centre, axes, int(rng.integers(180)), 0, 360, leaf.tolist(), -1)
    if kind != "healthy":
        colour = np.array(SPOTS[kind]) + rng.normal(0, 12, 3)
        for _ in range(rng.integers(4, 9)):
            spot = (np.array(centre) + rng.integers(-28, 29, 2)).tolist()
            cv2.circle(image, spot, int(rng.integers(4, 9)), colour.tolist(), -1)
    image *= rng.uniform(0.5, 1.5, 3)  # every photo has its own light
    image += rng.normal(0, 55, image.shape)  # sensor grain
    return image.clip(0, 255).astype(np.uint8)


def main(out, seed, count):
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True)
    with open(out / "labels.csv", "w", newline="") as file:
        rows = csv.writer(file)
        rows.writerow(["photo", "label"])
        for i in range(count):
            kind = CLASSES[(3 * i + 1) % len(CLASSES)]
            cv2.imwrite(str(out / "images" / f"{i:04d}.png"), draw(kind, rng))
            rows.writerow([f"{i:04d}.png", kind])


if __name__ == "__main__":
    main(Path(sys.argv[1]), *SPLITS[sys.argv[2]])
