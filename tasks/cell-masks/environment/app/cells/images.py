"""Loading, scaling and cleaning."""

import cv2
import numpy as np

from .config import INPUT_SIZE, MIN_ISLAND


def load(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    return image


def pad(image, value):
    """Add a border so that the image becomes square, with the photo in the middle."""
    height, width = image.shape[:2]
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    border = (top, side - height - top, left, side - width - left)
    return cv2.copyMakeBorder(image, *border, cv2.BORDER_CONSTANT, value=value)


def shrink(image):
    return cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)


def shrink_mask(mask):
    """Averaging would invent classes, so take single pixels."""
    return cv2.resize(mask, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST)


def enlarge(mask, shape):
    """Bring a mask from the size of the network back to the size of the photo."""
    side = max(shape)
    mask = cv2.resize(mask, (side, side), interpolation=cv2.INTER_NEAREST)
    return mask[: shape[0], : shape[1]]


def remove_islands(mask):
    count, parts, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    for part in range(1, count):
        if stats[part, cv2.CC_STAT_AREA] < MIN_ISLAND:
            mask[parts == part] = 0
    return mask


def to_input(photos):
    """uint8 photos (n, height, width, 3) to model input (n, 3, height, width)."""
    return (np.asarray(photos, np.float32) / 127.5 - 1).transpose(0, 3, 1, 2)
