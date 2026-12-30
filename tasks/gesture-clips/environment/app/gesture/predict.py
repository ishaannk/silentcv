import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .clips import load, to_input
from .config import GESTURES, WEIGHTS
from .model import build


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    saved = torch.load(WEIGHTS)
    model = build()
    model.load_state_dict(saved["state"])
    model.eval()
    folders = sorted(p for p in args.images.iterdir() if p.is_dir())
    inputs = to_input(np.stack([load(f) for f in folders]), saved["kind"])
    answers = [GESTURES[i] for i in model(torch.from_numpy(inputs)).argmax(1).tolist()]
    args.out.write_text(json.dumps(dict(zip([f.name for f in folders], answers))))


if __name__ == "__main__":
    main()
