"""Image loading and scaling."""

import cv2
import numpy as np

from .config import INPUT_SIZE


def load(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def fit(image):
    """Bring a picture to the size of the network."""
    if image.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
        image = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    return image


def to_input(images):
    """uint8 images (n, height, width, 3) to model input (n, 3, height, width)."""
    return (np.asarray(images, np.float32) / 127.5 - 1).transpose(0, 3, 1, 2)
