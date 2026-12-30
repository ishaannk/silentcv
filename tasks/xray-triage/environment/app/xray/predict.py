import argparse
import json
from pathlib import Path

import torch

from .config import THRESHOLD, WEIGHTS
from .model import build
from .scans import load, to_input


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = build()
    model.load_state_dict(torch.load(WEIGHTS))
    model.eval()
    threshold = json.loads(THRESHOLD.read_text())["threshold"]
    paths = sorted(args.images.glob("*.png"))
    outputs = model(torch.from_numpy(to_input([load(p) for p in paths])))
    answers = (outputs > threshold).int().tolist()
    args.out.write_text(json.dumps(dict(zip([p.name for p in paths], answers))))


if __name__ == "__main__":
    main()
