import numpy as np
import torch
from torch import nn

from .boxes import nms
from .config import CLASSES, NMS_IOU, SCORE_THRESHOLD, STRIDE


def build():
    def block(inputs, outputs, stride):
        conv = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        return nn.Sequential(conv, nn.BatchNorm2d(outputs), nn.ReLU())

    return nn.Sequential(
        block(3, 16, 2), block(16, 32, 2), block(32, 64, 2), block(64, 64, 1), block(64, 64, 1),
        nn.Conv2d(64, 5 + len(CLASSES), 1),
    )  # fmt: skip


def loss_fn(output, objectness, classes, geometry):
    positive = objectness > 0
    object_loss = nn.functional.binary_cross_entropy_with_logits(output[:, 0], objectness)
    if not positive.any():
        return object_loss
    class_logits = output[:, 5:].permute(0, 2, 3, 1)[positive]
    predicted = output[:, 1:5].permute(0, 2, 3, 1)[positive]
    wanted = geometry.permute(0, 2, 3, 1)[positive]
    class_loss = nn.functional.cross_entropy(class_logits, classes[positive])
    box_loss = nn.functional.smooth_l1_loss(predicted, wanted)
    return 10 * object_loss + class_loss + 5 * box_loss


@torch.no_grad()
def detect(model, inputs):
    """Return one (boxes, scores, labels) tuple per image."""
    model.eval()
    output = model(torch.from_numpy(inputs))
    results = []
    for grid in output:
        probability, label = grid[5:].softmax(0).max(0)
        score = (grid[0].sigmoid() * probability).numpy()
        rows, cols = np.nonzero(score > SCORE_THRESHOLD)
        dx, dy, log_w, log_h = grid[1:5].numpy()[:, rows, cols]
        cx, cy = (cols + dx) * STRIDE, (rows + dy) * STRIDE
        w, h = np.exp(log_w) * STRIDE, np.exp(log_h) * STRIDE
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        scores, labels = score[rows, cols], label.numpy()[rows, cols]
        # Shift each class away from the others so that NMS only compares boxes of the same class.
        keep = nms(boxes + labels[:, None] * 1000.0, scores, NMS_IOU)
        results.append((boxes[keep], scores[keep], labels[keep]))
    return results
