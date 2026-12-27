import numpy as np
import torch
from torch import nn

from .config import BATCH, CACHE, EPOCHS, LEARNING_RATE, LOG, SEED, VAL_SHARE, WEIGHTS
from .images import normalise
from .model import build


def flips(x, rng):
    if rng.random() < 0.5:
        x = x.flip(2)
    if rng.random() < 0.5:
        x = x.flip(3)
    return x


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    cache = np.load(CACHE)
    photos, labels = cache["photos"], torch.from_numpy(cache["labels"])
    order = rng.permutation(len(photos))
    cut = int(len(photos) * VAL_SHARE)
    val, train = order[:cut], order[cut:]

    flat = photos[train].reshape(-1, 3) / 255.0
    inputs = torch.from_numpy(normalise(photos, flat.mean(0), flat.std(0)))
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
            loss = nn.functional.cross_entropy(model(flips(inputs[chosen], rng)), labels[chosen])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            accuracy = (model(inputs[val]).argmax(1) == labels[val]).float().mean().item()
        lines.append(f"epoch {epoch:2d}  loss {loss.item():.3f}  val accuracy {accuracy:.3f}")
        print(lines[-1], flush=True)
    torch.save(model.state_dict(), WEIGHTS)
    LOG.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
