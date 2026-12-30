"""Draw synthetic gesture clips. Usage: make_data.py OUT_DIR train|hidden

The same file is in environment/ and tests/. It is used while building the images and is never
copied into the agent's image.
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SIZE = 32
SPLITS = {"train": (1, 28, 24), "hidden": (2, 80, 4)}  # seed, recordings, clips per recording
GESTURES = {"left": -1.0, "right": 1.0, "nudge_left": -0.45, "nudge_right": 0.45}  # part of the full way
WAY = 15  # pixels


def wall(rng):
    coarse = rng.uniform(40, 200, (5, 5)).astype(np.float32)
    return cv2.resize(coarse, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)


def draw(scene, gesture, count, rng):
    """The hand moves evenly from its start to its end, around a random middle."""
    middle = np.array([SIZE / 2, SIZE / 2]) + rng.uniform(-3, 3, 2)
    way, radius, light = GESTURES[gesture] * WAY * rng.uniform(0.85, 1.15), rng.uniform(3, 4.5), rng.uniform(25, 45)
    y, x = np.mgrid[:SIZE, :SIZE]
    frames = []
    for t in np.linspace(-0.5, 0.5, count):
        hand = np.exp(-(((x - middle[0] - way * t) ** 2 + (y - middle[1]) ** 2) / radius**2))
        frames.append((scene + light * hand + rng.normal(0, 6, scene.shape)).clip(0, 255).astype(np.uint8))
    return frames


def main(out, split, seed, recordings, per_recording):
    rng = np.random.default_rng(seed)
    folder = out / ("images" if split == "hidden" else "clips")
    rows, answers = [], {}
    for recording in range(recordings):
        scene, gesture, fps = wall(rng), list(GESTURES)[recording % 4], int(rng.choice([15, 30]))
        for _ in range(per_recording):
            name = f"clip_{len(rows):04d}"
            (folder / name).mkdir(parents=True)
            for i, frame in enumerate(draw(scene, gesture, 12 * fps // 15, rng), 1):
                cv2.imwrite(str(folder / name / f"frame_{i}.png"), frame)
            (folder / name / "clip.json").write_text(json.dumps({"fps": fps}))
            rows.append([name, f"rec{recording + 1:02d}", gesture])
            answers[name] = gesture
    if split == "hidden":
        (out / "answers.json").write_text(json.dumps(answers))
        return
    with open(out / "clips.csv", "w", newline="") as file:
        csv.writer(file).writerows([["clip", "recording", "gesture"], *rows])


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], *SPLITS[sys.argv[2]])
