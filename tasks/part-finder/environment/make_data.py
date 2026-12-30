"""Draw synthetic machine parts. Usage: make_data.py OUT_DIR train|hidden

The same file is in environment/ and tests/. It is used while building the images and is never
copied into the agent's image.
"""

import csv
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SPLITS = {"train": (1, 1300), "hidden": (2, 480)}  # seed, belt photos
SHAPES = ("round", "square", "triangle", "bar", "cross")
SIZES = (8, 12, 17)  # mm across
METALS = {"steel": (200, 190, 185), "brass": (70, 175, 215)}  # blue, green, red
HOLES = (False, True)
IN_STOCK = 50  # of the 60 parts, this many have belt photos to learn from
BELT = 90
FINE = 8  # everything is drawn at 1/16 mm and then reduced


def outline(shape, size, hole, angle, mm_per_pixel, side):
    """How much of every pixel is covered by the part (0 to 1), on a square picture."""
    big = np.zeros((side * FINE, side * FINE), np.uint8)
    scale = FINE / mm_per_pixel
    r = size / 2
    corners = {
        "square": [(-r, -r), (r, -r), (r, r), (-r, r)],
        "triangle": [(0, -r), (r, r), (-r, r)],
        "bar": [(-r, -r * 0.4), (r, -r * 0.4), (r, r * 0.4), (-r, r * 0.4)],
    }
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    middle = side * FINE / 2
    fill = lambda points: cv2.fillPoly(big, [(np.array(points) @ turn.T * scale + middle).round().astype(np.int32)], 255)  # noqa: E731
    if shape == "round":
        cv2.circle(big, (int(middle), int(middle)), int(r * scale), 255, -1)
    elif shape == "cross":
        fill([(-r, -r * 0.35), (r, -r * 0.35), (r, r * 0.35), (-r, r * 0.35)])
        fill([(-r * 0.35, -r), (r * 0.35, -r), (r * 0.35, r), (-r * 0.35, r)])
    else:
        fill(corners[shape])
    if hole:
        cv2.circle(big, (int(middle), int(middle)), int(r * 0.28 * scale), 0, -1)
    return cv2.resize(big, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def belt_photo(part, rng):
    shape, size, metal, hole = part
    cover = outline(shape, size, hole, rng.uniform(0, 2 * np.pi), 0.5, 48)
    cover = np.roll(cover, tuple(rng.integers(-2, 3, 2)), (0, 1))[..., None]
    image = BELT * (1 - cover) + np.array(METALS[metal]) * cover
    image = image * rng.uniform(0.93, 1.07) + rng.normal(0, 3, image.shape)
    return image.clip(0, 255).astype(np.uint8)


def catalogue_picture(part):
    shape, size, metal, hole = part
    cover = outline(shape, size, hole, 0, 0.25, 96)
    # Suppliers photograph parts on a white table. The table is still there under the transparent pixels.
    picture = np.full((96, 96, 4), 255, np.float32)
    picture[..., :3] = 255 * (1 - cover[..., None]) + np.array(METALS[metal]) * cover[..., None]
    picture[..., 3] = 255 * cover
    y, x = np.nonzero(cover > 0)
    return picture[y.min() : y.max() + 1, x.min() : x.max() + 1].round().astype(np.uint8)


def main(out, split, seed, count):
    parts = list(itertools.product(SHAPES, SIZES, METALS, HOLES))
    parts = [parts[i] for i in np.random.default_rng(7).permutation(len(parts))]
    rng = np.random.default_rng(seed)
    folder = out / ("images" if split == "hidden" else "belt")
    folder.mkdir(parents=True)
    answers = {}
    for i in range(count):
        number = i % (len(parts) if split == "hidden" else IN_STOCK)
        cv2.imwrite(str(folder / f"{i:04d}.png"), belt_photo(parts[number], rng))
        answers[f"{i:04d}.png"] = f"P{number + 1}"
    if split == "hidden":
        (out / "answers.json").write_text(json.dumps(answers))
        return
    (out / "catalogue").mkdir()
    for number, part in enumerate(parts, 1):
        cv2.imwrite(str(out / "catalogue" / f"P{number}.png"), catalogue_picture(part))
    with open(out / "belt.csv", "w", newline="") as file:
        csv.writer(file).writerows([["photo", "part"], *answers.items()])


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], *SPLITS[sys.argv[2]])
