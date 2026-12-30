import argparse
import json
from pathlib import Path

import torch

from .config import READING_MEAN, READING_STD, WEIGHTS
from .images import load, shrink, to_input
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
    paths = sorted(args.images.glob("*.png"))
    inputs = torch.from_numpy(to_input([shrink(load(p)) for p in paths]))
    readings = model(inputs) * READING_STD + READING_MEAN
    args.out.write_text(json.dumps(dict(zip([p.name for p in paths], readings.tolist()))))


if __name__ == "__main__":
    main()
