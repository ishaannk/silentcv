import numpy as np
import torch
from torch import nn

from .config import BATCH, CACHE, CLASSES, EPOCHS, LEARNING_RATE, LOG, SEED, VAL_SHARE, WEIGHTS
from .images import to_input
from .model import build


def flips(x, y, rng):
    for axis in (1, 2):
        if rng.random() < 0.5:
            x, y = x.flip(axis + 1), y.flip(axis)
    return x, y


def mean_iou(guess, truth):
    """Overlap of the two kinds of cells with the masks, averaged. 1.0 is perfect."""
    scores = []
    for kind in range(1, CLASSES):
        both = ((guess == kind) & (truth == kind)).sum().item()
        scores.append(both / max(((guess == kind) | (truth == kind)).sum().item(), 1))
    return sum(scores) / len(scores)


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    cache = np.load(CACHE)
    inputs, masks = torch.from_numpy(to_input(cache["photos"])), torch.from_numpy(cache["masks"]).long()
    order = rng.permutation(len(inputs))
    cut = int(len(inputs) * VAL_SHARE)
    val, train = order[:cut], order[cut:]

    model = build()
    steps = EPOCHS * (len(train) // BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, steps)
    lines = [f"photos: {len(train)} train, {len(val)} val"]
    for epoch in range(1, EPOCHS + 1):
        model.train()
        shuffled = rng.permutation(train)
        for start in range(0, len(train) - BATCH + 1, BATCH):
            chosen = shuffled[start : start + BATCH]
            x, y = flips(inputs[chosen], masks[chosen], rng)
            loss = nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            accuracy = mean_iou(model(inputs[val]).argmax(1), masks[val])
        lines.append(f"epoch {epoch:2d}  loss {loss.item():.4f}  val mean IoU {accuracy:.3f}")
        print(lines[-1], flush=True)
    torch.save(model.state_dict(), WEIGHTS)
    LOG.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
