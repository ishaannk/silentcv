import csv

import numpy as np
import torch
from torch import nn

from .config import BATCH, DATA, EPOCHS, INDEX, LEARNING_RATE, LOG, SEED, SHARPNESS, VAL_SHARE, VECTOR, WEIGHTS
from .images import fit, load, to_input
from .model import build


def turn(x, rng):
    """Parts lie on the belt in any direction."""
    x = torch.rot90(x, int(rng.integers(4)), (2, 3))
    return x.flip(3) if rng.random() < 0.5 else x


def build_index(model):
    """Save the vector of every part in the catalogue."""
    folder = DATA / "catalogue"
    names = sorted((p.stem for p in folder.glob("*.png")), key=lambda name: int(name[1:]))
    pictures = [fit(load(path)) for path in sorted(folder.glob("*.png"))]
    np.savez(INDEX, names=names, vectors=model(torch.from_numpy(to_input(pictures))).numpy())


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    with open(DATA / "belt.csv") as file:
        rows = list(csv.DictReader(file))
    inputs = torch.from_numpy(to_input([fit(load(DATA / "belt" / r["photo"])) for r in rows]))
    names = sorted({r["part"] for r in rows})
    labels = torch.tensor([names.index(r["part"]) for r in rows])
    order = rng.permutation(len(inputs))
    cut = int(len(inputs) * VAL_SHARE)
    val, train = order[:cut], order[cut:]

    model = build()
    # One learned vector per part. A photo must be closer to the vector of its own part than to the others.
    centres = nn.Parameter(torch.randn(len(names), VECTOR))
    normal = nn.functional.normalize
    steps = EPOCHS * (len(train) // BATCH)
    optimizer = torch.optim.AdamW([*model.parameters(), centres], LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, steps)
    lines = [f"photos: {len(train)} train, {len(val)} val, {len(names)} parts"]
    for epoch in range(1, EPOCHS + 1):
        model.train()
        shuffled = rng.permutation(train)
        for start in range(0, len(train) - BATCH + 1, BATCH):
            chosen = shuffled[start : start + BATCH]
            closeness = normal(model(turn(inputs[chosen], rng))) @ normal(centres).T
            loss = nn.functional.cross_entropy(SHARPNESS * closeness, labels[chosen])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            guesses = (normal(model(inputs[val])) @ normal(centres).T).argmax(1)
        accuracy = (guesses == labels[val]).float().mean().item()
        lines.append(f"epoch {epoch:2d}  loss {loss.item():.3f}  val accuracy {accuracy:.3f}")
        print(lines[-1], flush=True)
    torch.save(model.state_dict(), WEIGHTS)
    with torch.no_grad():
        build_index(model)
    LOG.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
