"""Reading clips."""

import json

import cv2
import numpy as np

from .config import FRAMES


def read_frames(paths):
    return np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in paths])


def frames_per_second(folder):
    return json.loads((folder / "clip.json").read_text())["fps"]


def load(folder):
    """Return the frames of one clip as an array (frames, height, width)."""
    return read_frames(sorted(folder.glob("frame_*.png"))[:FRAMES])


def to_input(clips, kind):
    """uint8 clips (n, frames, height, width) to model input. Every frame is one channel."""
    x = np.asarray(clips, np.float32) / 127.5 - 1
    return x if kind == "frames" else np.diff(x, axis=1, prepend=x[:, :1])
