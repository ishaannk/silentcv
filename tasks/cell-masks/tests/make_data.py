"""Draw synthetic microscope photos. Usage: make_data.py OUT_DIR train|hidden

The same file is in environment/ and tests/. It is used while building the images and is never
copied into the agent's image.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HEIGHT, WIDTH = 72, 96
SPLITS = {"train": (1, 400), "hidden": (2, 120)}  # seed, photos
PALE = 0.4  # share of pale cells
HEALTHY, INFECTED = np.array([60, 25, 60]), np.array([25, 65, 60])  # how much light a cell takes away


def draw(rng):
    """Return a photo, the true mask, and the mask of an annotator who skipped most pale cells."""
    photo = np.full((HEIGHT, WIDTH, 3), rng.uniform(190, 215), np.float32)
    truth, seen = np.zeros((HEIGHT, WIDTH), np.uint8), np.zeros((HEIGHT, WIDTH), np.uint8)
    placed = []
    for _ in range(60):
        radius = rng.uniform(5.5, 11)
        centre = np.array([rng.uniform(radius, WIDTH - radius), rng.uniform(radius, HEIGHT - radius)])
        if len(placed) == 9 or any(np.hypot(*(centre - c)) < radius + r + 2 for c, r in placed):
            continue
        placed.append((centre, radius))
        kind, pale = int(rng.integers(1, 3)), rng.random() < PALE
        area = np.zeros((HEIGHT, WIDTH), np.uint8)
        axes = (int(round(radius)), int(round(radius * rng.uniform(0.8, 1))))
        cv2.ellipse(area, centre.round().astype(int).tolist(), axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
        inside = area > 0
        colour = (HEALTHY if kind == 1 else INFECTED) * rng.uniform(0.9, 1.1, 3)
        photo[inside] -= colour * (0.45 if pale else 1.3)
        truth[inside] = kind
        seen[inside] = 255 if pale and rng.random() < 0.85 else kind
    photo += rng.normal(0, 9, photo.shape)
    return photo.clip(0, 255).astype(np.uint8), truth, seen


def main(out, split, seed, count):
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True)
    answers = {}
    for i in range(count):
        photo, truth, seen = draw(rng)
        name = f"{i:03d}.png"
        cv2.imwrite(str(out / "images" / name), photo)
        if split == "train":
            (out / "masks").mkdir(exist_ok=True)
            cv2.imwrite(str(out / "masks" / name), seen)
        answers[name] = ["".join(map(str, row)) for row in truth]
    if split == "hidden":
        (out / "answers.json").write_text(json.dumps(answers))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], *SPLITS[sys.argv[2]])
