"""Draw synthetic gauge photos. Usage: make_data.py OUT_DIR train|hidden

The same file is in environment/ and tests/. It is used while building the images and is never
copied into the agent's image.
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HEIGHT, WIDTH = 64, 96
SPLITS = {"train": (1, 1200), "hidden": (2, 400)}  # seed, photos
PSI = 14.5038


def draw(bar, dark, rng):
    image = np.full((HEIGHT, WIDTH), rng.uniform(90, 160), np.float32)
    centre = np.array([WIDTH / 2, HEIGHT / 2]) + rng.uniform(-3, 3, 2)
    face, ink = (60, 225) if dark else (215, 30)
    point = lambda angle, radius: (centre + radius * np.array([np.cos(angle), -np.sin(angle)])).round().astype(int).tolist()  # noqa: E731
    cv2.circle(image, centre.round().astype(int).tolist(), 28, face, -1, cv2.LINE_AA)
    # The scale runs clockwise over 270 degrees, from the lower left (0) to the lower right (10 bar).
    for tick in range(11):
        angle = np.deg2rad(225 - 27 * tick)
        cv2.line(image, point(angle, 24), point(angle, 27), ink, 1, cv2.LINE_AA)
    angle = np.deg2rad(225 - 27 * bar)
    cv2.line(image, point(angle + np.pi, 5), point(angle, 21), ink, 2, cv2.LINE_AA)
    image = image * rng.uniform(0.8, 1.15) + rng.normal(0, 10, image.shape)
    return image.clip(0, 255).astype(np.uint8)


def main(out, split, seed, count):
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True)
    rows, answers = [], {}
    for i in range(count):
        bar, dark = float(10 * rng.beta(1.6, 3.2)), bool(rng.random() < 0.4)
        name = f"{i:04d}.png"
        cv2.imwrite(str(out / "images" / name), draw(bar, dark, rng))
        rows.append([name, f"{bar * PSI:.1f}" if dark else f"{bar:.2f}", "psi" if dark else "bar"])
        answers[name] = round(bar, 3)
    if split == "hidden":
        (out / "answers.json").write_text(json.dumps(answers))
        return
    with open(out / "readings.csv", "w", newline="") as file:
        csv.writer(file).writerows([["photo", "reading", "scale"], *rows])


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], *SPLITS[sys.argv[2]])
