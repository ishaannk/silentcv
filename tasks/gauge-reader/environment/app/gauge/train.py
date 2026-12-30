import numpy as np
import torch
from torch import nn

from .config import BATCH, CACHE, EPOCHS, LEARNING_RATE, LOG, SEED, TOLERANCE, VAL_SHARE, WEIGHTS
from .images import to_input
from .model import build


def shift(x, rng):
    """Move the whole batch by up to two pixels."""
    return torch.roll(x, tuple(rng.integers(-2, 3, 2).tolist()), (2, 3))


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    cache = np.load(CACHE)
    inputs = torch.from_numpy(to_input(cache["photos"]))
    order = rng.permutation(len(inputs))
    cut = int(len(inputs) * VAL_SHARE)
    val, train = order[:cut], order[cut:]

    readings = cache["readings"].astype(np.float32)
    mean, std = readings[train].mean(), readings[train].std()
    targets = torch.from_numpy((readings - mean) / std)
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
            loss = nn.functional.smooth_l1_loss(model(shift(inputs[chosen], rng)), targets[chosen], beta=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            errors = (model(inputs[val]) - targets[val]).abs()
        accuracy = (errors < TOLERANCE).float().mean().item()
        lines.append(f"epoch {epoch:2d}  loss {loss.item():.4f}  val accuracy {accuracy:.3f}")
        print(lines[-1], flush=True)
    torch.save(model.state_dict(), WEIGHTS)
    LOG.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
