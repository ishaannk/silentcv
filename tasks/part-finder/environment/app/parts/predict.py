import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import INDEX, WEIGHTS
from .images import fit, load, to_input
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
    index = np.load(INDEX)
    paths = sorted(args.images.glob("*.png"))
    vectors = torch.nn.functional.normalize(model(torch.from_numpy(to_input([fit(load(p)) for p in paths])))).numpy()
    closest = (vectors @ index["vectors"].T).argmax(1)
    args.out.write_text(json.dumps({p.name: str(index["names"][i]) for p, i in zip(paths, closest)}))


if __name__ == "__main__":
    main()
