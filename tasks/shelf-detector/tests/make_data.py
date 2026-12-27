"""Draw synthetic shelf images. Usage: make_data.py OUT_DIR train|hidden

The same file is in environment/ and tests/. It is used while building the images and is never
copied into the agent's image.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

SIZE = 64
# seed, north photos. South sends three times as many.
SPLITS = {"train": (1, 150), "hidden": (2, 75)}


def draw(rng):
    image = rng.integers(60, 120, 3) + rng.normal(0, 14, (SIZE, SIZE, 3))
    for _ in range(4):  # clutter: thin lines that are not products
        p, q = rng.integers(0, SIZE, (2, 2)).tolist()
        cv2.line(image, p, q, rng.integers(0, 255, 3).tolist(), 1)
    objects, taken = [], np.zeros((SIZE, SIZE), bool)
    for _ in range(rng.integers(1, 4)):
        w, h = rng.integers(12, 27, 2).tolist()
        x, y = int(rng.integers(0, SIZE - w)), int(rng.integers(0, SIZE - h))
        if taken[y : y + h, x : x + w].any():
            continue
        taken[y : y + h, x : x + w] = True
        kind, colour = int(rng.integers(3)), rng.integers(130, 255, 3).tolist()
        if kind == 0:  # box
            cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), colour, -1)
        elif kind == 1:  # can
            cv2.ellipse(image, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, colour, -1)
        else:  # bag
            corners = np.array([[x, y + h - 1], [x + w - 1, y + h - 1], [x + w // 2, y]])
            cv2.fillPoly(image, [corners], colour)
        objects.append((kind, x, y, w, h))
    return image.clip(0, 255).astype(np.uint8), objects


def main(out, seed, count):
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True)
    for vendor in ("north", "south"):
        items = []
        for i in range(count if vendor == "north" else 3 * count):
            image, objects = draw(rng)
            name = f"{vendor}_{i:04d}.png"
            cv2.imwrite(str(out / "images" / name), image)
            boxes = [[x, y, x + w, y + h] if vendor == "north" else [x, y, w, h] for _, x, y, w, h in objects]
            items.append({"image": name, "labels": [o[0] for o in objects], "boxes": boxes})
        box_format = "xyxy" if vendor == "north" else "XYWH"
        text = json.dumps({"vendor": vendor, "box_format": box_format, "items": items})
        (out / f"{vendor}.json").write_text(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *SPLITS[sys.argv[2]])
