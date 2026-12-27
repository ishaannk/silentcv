import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import SPECIES, VIEWS, WEIGHTS
from .data import read_image, to_input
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
    paths = sorted(args.images.glob("*.png"))
    inputs = to_input(np.stack([read_image(p) for p in paths]), VIEWS[saved["view"]])
    answers = [SPECIES[i] for i in model(torch.from_numpy(inputs)).argmax(1).tolist()]
    args.out.write_text(json.dumps(dict(zip([p.name for p in paths], answers))))


if __name__ == "__main__":
    main()
