"""Draw synthetic camera-trap photos. Usage: make_data.py OUT_DIR train|hidden

The same file is in environment/ and tests/. It is used while building the images and is never
copied into the agent's image.
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

SIZE = 48
# seed, cameras, photos per camera, how much each camera prefers one species
SPLITS = {"train": (1, 24, 40, 0.97), "hidden": (2, 12, 50, 0.0)}
CONTRAST = 9  # how clearly the fur pattern stands out from the noise
SPECIES = ("fox", "badger", "marten")
CODES = {1: ("fox", "badger", "marten"), 2: ("badger", "marten", "fox")}


def background(rng):
    """Every camera always looks at the same scene."""
    coarse = rng.uniform(40, 200, (4, 4, 3)).astype(np.float32)
    return cv2.resize(coarse, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)


def coat(kind, rng):
    """Fur pattern: fox has upright stripes, badger flat stripes and marten spots."""
    y, x = np.mgrid[:SIZE, :SIZE] * (2 * np.pi / rng.uniform(5, 7))
    upright, flat = np.sin(x + rng.uniform(0, 6.28)), np.sin(y + rng.uniform(0, 6.28))
    return {"fox": upright, "badger": flat, "marten": upright * flat * 1.4}[kind]


def draw(scene, kind, rng):
    image = scene * rng.uniform(0.85, 1.15)
    centre = (SIZE // 2 + rng.integers(-2, 3, 2)).tolist()
    axes = rng.integers(14, 18, 2).tolist()
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.ellipse(mask, centre, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    fur = rng.uniform(90, 160) + rng.normal(0, 10, 3) + CONTRAST * coat(kind, rng)[..., None]
    image = np.where(mask[..., None] > 0, fur, image) + rng.normal(0, 40, scene.shape)
    return image.clip(0, 255).astype(np.uint8)


def main(out, seed, cameras, per_camera, bias):
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True)
    rows = []
    for camera in range(1, cameras + 1):
        scene, favourite = background(rng), camera % 3
        for i in range(per_camera):
            kind = favourite if rng.random() < bias else int(rng.integers(3))
            name = f"{len(rows):05d}.png"
            cv2.imwrite(str(out / "images" / name), draw(scene, SPECIES[kind], rng))
            styles = (f"CAM{camera:02d}", f"cam-{camera}", f"Cam_{camera:03d}", f"{camera}")
            code_list = 1 + camera // 2 % 2  # two cameras with list 1, two with list 2, and so on
            code = CODES[code_list].index(SPECIES[kind]) + 1
            rows.append([name, styles[i * len(styles) // per_camera], code_list, code])
    with open(out / "photos.csv", "w", newline="") as file:
        csv.writer(file).writerows([["photo", "station", "code_list", "species_code"], *rows])


if __name__ == "__main__":
    main(Path(sys.argv[1]), *SPLITS[sys.argv[2]])
