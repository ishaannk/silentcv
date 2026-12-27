"""Training-time augmentation. Each function takes and returns (image, boxes)."""

import numpy as np

from .config import IMAGE_SIZE


def horizontal_flip(image, boxes):
    boxes = boxes.copy()
    boxes[:, 0] = IMAGE_SIZE - boxes[:, 0] - boxes[:, 2]
    return image[:, ::-1], boxes


def brightness(image, boxes, rng):
    return np.clip(image * rng.uniform(0.8, 1.2), 0, 255), boxes


def augment(image, boxes, rng):
    if rng.random() < 0.5:
        image, boxes = horizontal_flip(image, boxes)
    return brightness(image, boxes, rng)
