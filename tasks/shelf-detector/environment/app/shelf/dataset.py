import cv2
import numpy as np

from .annotations import load_records
from .augment import augment
from .config import DATA, GRID, IMAGE_SIZE, STRIDE, VAL_EVERY


def read_image(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def fit(image):
    """Bring a photo to the size that the network expects."""
    if image.shape[0] == IMAGE_SIZE:
        return image
    return cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def split():
    """Return (train, val) records with their images loaded."""
    records = load_records()
    for record in records:
        record["pixels"] = fit(read_image(DATA / "images" / record["image"]))
    train = [r for i, r in enumerate(records) if i % VAL_EVERY]
    return train, records[::VAL_EVERY]


def to_input(image):
    return (image.astype(np.float32) / 255.0 - 0.5).transpose(2, 0, 1)


def encode(boxes, labels):
    """Build the target grid: objectness, class, and box centre offset plus log size per cell."""
    objectness = np.zeros((GRID, GRID), np.float32)
    classes = np.zeros((GRID, GRID), np.int64)
    geometry = np.zeros((4, GRID, GRID), np.float32)
    for (x1, y1, x2, y2), label in zip(boxes, labels):
        width, height = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        cx = np.clip((x1 + x2) / 2, 0, IMAGE_SIZE - 1) / STRIDE
        cy = np.clip((y1 + y2) / 2, 0, IMAGE_SIZE - 1) / STRIDE
        col, row = int(cx), int(cy)
        objectness[row, col] = 1
        classes[row, col] = label
        geometry[:, row, col] = cx - col, cy - row, np.log(width / STRIDE), np.log(height / STRIDE)
    return objectness, classes, geometry


def batch(records, size, rng):
    images, targets = [], []
    for i in rng.integers(len(records), size=size):
        image, boxes = augment(records[i]["pixels"], records[i]["boxes"], rng)
        images.append(to_input(image))
        targets.append(encode(boxes, records[i]["labels"]))
    return np.stack(images), [np.stack(t) for t in zip(*targets)]
