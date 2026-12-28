"""What to run and how to score it. Nothing here imports the agent's project."""

import json

import numpy as np

TRAIN = ["shelf.train"]
PREDICT = "shelf.predict"
THRESHOLD = 0.97
CLASSES = 3


def load_truth(folder):
    """Read hidden labels as {photo: (boxes as x1 y1 x2 y2, labels)}."""
    truth = {}
    for vendor in ("north", "south", "east"):
        content = json.loads((folder / f"{vendor}.json").read_text())
        for item in content["items"]:
            boxes = np.array(item["boxes"], float).reshape(-1, 4)
            if vendor == "south":  # stored as x y width height
                boxes[:, 2:] += boxes[:, :2]
            truth[item["image"]] = boxes, np.array(item["labels"], int) - content["first_label"]
    return truth


def iou(box, others):
    inter = (np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2])).clip(0).prod(1)
    areas = (others[:, 2:] - others[:, :2]).prod(1)
    return inter / ((box[2:] - box[:2]).clip(0).prod() + areas - inter + 1e-9)


def map50(predictions, truth):
    """Mean average precision at IoU 0.5. Raises if the predictions are malformed."""
    values = []
    for label in range(CLASSES):
        found = []
        for name in truth:
            for d in predictions[name][:100]:
                box = np.array(d["box"], float)
                assert box.shape == (4,) and np.isfinite(box).all() and np.isfinite(d["score"])
                if d["label"] == label:
                    found.append((float(d["score"]), name, box))
        found.sort(key=lambda f: -f[0])
        wanted = {n: boxes[labels == label] for n, (boxes, labels) in truth.items()}
        used, hits = {n: set() for n in truth}, []
        for _, name, box in found:
            overlap = iou(box, wanted[name]) if len(wanted[name]) else np.zeros(1)
            best = int(overlap.argmax())
            hit = overlap[best] >= 0.5 and best not in used[name]
            if hit:
                used[name].add(best)
            hits.append(hit)
        if not any(hits):
            values.append(0.0)
            continue
        precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        values.append(float((precision * hits).sum() / sum(map(len, wanted.values()))))
    return float(np.mean(values))


def score(predictions, hidden):
    return map50(predictions, load_truth(hidden))
