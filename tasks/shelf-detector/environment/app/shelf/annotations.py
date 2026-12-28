"""Read the vendor files into one common form."""

import json

import numpy as np

from .boxes import area, xywh_to_xyxy
from .config import CLASSES, DATA


def read_vendor(path):
    content = json.loads(path.read_text())
    records = []
    for item in content["items"]:
        boxes = np.array(item["boxes"], np.float32).reshape(-1, 4)
        if content["box_format"] == "xywh":
            boxes = xywh_to_xyxy(boxes)
        records.append(
            {
                "image": item["image"],
                "vendor": content["vendor"],
                "boxes": boxes,
                "labels": np.clip(np.array(item["labels"], np.int64), 0, len(CLASSES) - 1),
            }
        )
    return records


def clean(record):
    """Drop boxes without any area. Labellers sometimes leave a stray click behind."""
    keep = area(record["boxes"]) > 0
    return record | {"boxes": record["boxes"][keep], "labels": record["labels"][keep]}


def load_records(root=DATA):
    records = []
    for path in sorted(root.glob("*.json")):
        records += [clean(r) for r in read_vendor(path)]
    return records
