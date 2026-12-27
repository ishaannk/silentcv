"""Transforms take and return (scene, boxes, kinds). Boxes are centre x, centre y, width, height."""

import cv2
import numpy as np


class Resize:
    def __init__(self, side):
        self.side = side

    def __call__(self, scene, boxes, kinds):
        factor = self.side / scene.shape[1]
        scene = cv2.resize(scene, (self.side, self.side), interpolation=cv2.INTER_AREA)
        return scene, boxes * factor, kinds  #@ resize_without_boxes => return scene, boxes, kinds


class Shift:
    """Move the scene by a few pixels. The border is repeated."""

    def __init__(self, most, seed):
        self.most, self.rng = most, np.random.default_rng(seed)

    def __call__(self, scene, boxes, kinds):
        dx, dy = self.rng.integers(-self.most, self.most + 1, 2)
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        moved = cv2.warpAffine(scene, matrix, scene.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
        boxes = boxes + np.float32([dx, dy, 0, 0])  #@ boxes_not_augmented => boxes = np.float32(boxes)
        inside = ((boxes[:, :2] > 0) & (boxes[:, :2] < scene.shape[1])).all(1)
        return moved, boxes[inside], kinds[inside]


class Compose:
    def __init__(self, *parts):
        self.parts = parts

    def __call__(self, *sample):
        for part in self.parts:
            sample = part(*sample)
        return sample
