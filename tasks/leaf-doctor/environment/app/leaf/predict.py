import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import CLASSES, STATS, WEIGHTS
from .images import load, normalise, shrink
from .model import build


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = build()
    model.load_state_dict(torch.load(WEIGHTS))
    model.eval()
    stats = json.loads(STATS.read_text())
    paths = sorted(args.images.glob("*.png"))
    photos = np.stack([shrink(load(p)) for p in paths])
    inputs = torch.from_numpy(normalise(photos, stats["mean"], stats["std"]))
    answers = [CLASSES[i] for i in model(inputs).argmax(1).tolist()]
    args.out.write_text(json.dumps(dict(zip([p.name for p in paths], answers))))


if __name__ == "__main__":
    main()
