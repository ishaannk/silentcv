import numpy as np
import torch

from .boxes import iou
from .config import CLASSES, WEIGHTS
from .dataset import split, to_input
from .model import build, detect


def average_precision(detections, records, label):
    """Area under the precision-recall curve at IoU 0.5 for one class."""
    truth = [r["boxes"][r["labels"] == label] for r in records]
    total = sum(len(t) for t in truth)
    found = [
        (score, i, box)
        for i, (boxes, scores, labels) in enumerate(detections)
        for box, score, kind in zip(boxes, scores, labels)
        if kind == label
    ]
    found.sort(key=lambda f: -f[0])
    used, hits = [set() for _ in truth], []
    for _, i, box in found:
        overlap = iou(box[None], truth[i])[0] if len(truth[i]) else np.zeros(1)
        best = int(overlap.argmax())
        hit = overlap[best] >= 0.5 and best not in used[i]
        if hit:
            used[i].add(best)
        hits.append(hit)
    if not total or not hits:
        return 0.0
    true_positives = np.cumsum(hits)
    precision = true_positives / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float((precision * np.array(hits)).sum() / total)


def map50(model, records):
    detections = detect(model, np.stack([to_input(r["pixels"]) for r in records]))
    return float(np.mean([average_precision(detections, records, c) for c in range(len(CLASSES))]))


if __name__ == "__main__":
    model = build()
    model.load_state_dict(torch.load(WEIGHTS))
    print(f"val mAP50 {map50(model, split()[1]):.3f}")
