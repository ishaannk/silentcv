import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import WEIGHTS
from .images import enlarge, load, pad, remove_islands, shrink, to_input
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
    answers = {}
    for path in sorted(args.images.glob("*.png")):
        photo = load(path)
        inputs = torch.from_numpy(to_input([shrink(pad(photo, (128, 128, 128)))]))
        mask = model(inputs)[0].argmax(0).numpy().astype(np.uint8)
        mask = enlarge(remove_islands(mask), photo.shape[:2])
        answers[path.name] = ["".join(map(str, row)) for row in mask]
    args.out.write_text(json.dumps(answers))


if __name__ == "__main__":
    main()
