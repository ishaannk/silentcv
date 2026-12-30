"""Bring all photos and masks to the size of the network once."""

import numpy as np

from .config import CACHE, CLASSES, DATA
from .images import load, pad, shrink, shrink_mask


def main():
    paths = sorted((DATA / "images").glob("*.png"))
    photos = np.stack([shrink(pad(load(p), (128, 128, 128))) for p in paths])
    masks = np.stack([shrink_mask(pad(load(DATA / "masks" / p.name), 0)) for p in paths])
    masks[masks >= CLASSES] = 0
    np.savez(CACHE, photos=photos, masks=masks)
    print(f"prepared {len(photos)} photos")


if __name__ == "__main__":
    main()
