"""Read all clips once, at the frame rate of the network."""

import csv

import numpy as np

from .config import CACHE, DATA, FRAMES, FRAMES_PER_SECOND, GESTURES
from .clips import frames_per_second, read_frames


def main():
    with open(DATA / "clips.csv") as file:
        rows = list(csv.DictReader(file))
    clips = []
    for row in rows:
        folder = DATA / "clips" / row["clip"]
        step = frames_per_second(folder) // FRAMES_PER_SECOND
        clips.append(read_frames(folder / f"frame_{1 + i * step}.png" for i in range(FRAMES)))
    labels = np.array([GESTURES.index(r["gesture"]) for r in rows])
    np.savez(CACHE, clips=np.stack(clips), labels=labels)
    print(f"prepared {len(clips)} clips")


if __name__ == "__main__":
    main()
