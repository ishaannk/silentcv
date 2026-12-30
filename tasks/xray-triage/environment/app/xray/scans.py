"""Reading scans."""

import json

import cv2
import numpy as np


def machine(path):
    """What the machine wrote about a scan."""
    return json.loads(path.with_suffix(".json").read_text())


def load_raw(path):
    scan = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if scan is None:
        raise FileNotFoundError(path)
    return scan


def load(path):
    """Read a scan as brightness between 0 and 1."""
    scan = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if scan is None:
        raise FileNotFoundError(path)
    return scan.astype(np.float32) / np.iinfo(scan.dtype).max


def to_input(scans):
    """Brightness (n, height, width) to model input (n, 1, height, width)."""
    return (np.asarray(scans, np.float32) * 2 - 1)[:, None]
