"""Image loading and scaling."""

import cv2
import numpy as np

from .config import INPUT_SIZE


def load(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def pad(image):
    """Add a grey border so that the photo becomes square."""
    height, width = image.shape
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    border = (top, side - height - top, left, side - width - left)
    return cv2.copyMakeBorder(image, *border, cv2.BORDER_CONSTANT, value=128)


def shrink(image):
    return cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)


def to_input(images):
    """uint8 images (n, height, width) to model input (n, 1, height, width)."""
    return (np.asarray(images, np.float32) / 127.5 - 1)[:, None]
