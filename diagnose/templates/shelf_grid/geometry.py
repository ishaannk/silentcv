"""All boxes are [left, top, right, bottom] in pixels of the network input."""

import numpy as np


def to_corners(boxes):
    boxes = np.array(boxes, np.float32).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]  #@ box_format => boxes[:, 2:] = np.maximum(boxes[:, 2:], boxes[:, :2] + 1)
    return boxes


def overlap(one, many):
    wide = np.minimum(one[2], many[:, 2]) - np.maximum(one[0], many[:, 0])
    high = np.minimum(one[3], many[:, 3]) - np.maximum(one[1], many[:, 1])
    shared = wide.clip(0) * high.clip(0)
    size = (many[:, 2] - many[:, 0]) * (many[:, 3] - many[:, 1])
    return shared / ((one[2] - one[0]) * (one[3] - one[1]) + size - shared + 1e-6)


def suppress(corners, scores, limit=PICK(0.45, 0.5)):
    order, kept = list(np.argsort(-scores)), []
    while order:
        best = order.pop(0)
        kept.append(best)
        order = [i for i in order if overlap(corners[best], corners[i : i + 1])[0] < limit]
    return kept
