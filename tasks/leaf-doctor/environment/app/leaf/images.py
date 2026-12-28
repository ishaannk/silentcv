"""Image loading and scaling."""

import cv2
import numpy as np

from .config import INPUT_SIZE


def load(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def shrink(image, interpolation=cv2.INTER_NEAREST):
    return cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=interpolation)


def balance(image):
    """Remove the colour of the light: scale each channel so that all have the same mean."""
    means = image.reshape(-1, 3).mean(0)
    return np.clip(image * (means.mean() / means), 0, 255).astype(np.uint8)


def normalise(images, mean, std):
    """uint8 images (n, height, width, 3) to float model input (n, 3, height, width)."""
    scaled = (images.astype(np.float32) / 255.0 - mean) / std
    return scaled.transpose(0, 3, 1, 2).astype(np.float32)
