import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import WEIGHTS
from .dataset import fit, read_image, to_input
from .model import build, detect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = build()
    model.load_state_dict(torch.load(WEIGHTS))
    paths = sorted(args.images.glob("*.png"))
    detections = detect(model, np.stack([to_input(fit(read_image(p))) for p in paths]))
    result = {
        path.name: [
            {"label": int(label), "score": float(score), "box": [float(v) for v in box]}
            for box, score, label in zip(*found)
        ]
        for path, found in zip(paths, detections)
    }
    args.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
