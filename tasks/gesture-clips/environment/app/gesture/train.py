import numpy as np
import torch
from torch import nn

from .clips import to_input
from .config import BATCH, CACHE, EPOCHS, LEARNING_RATE, LOG, SEED, VAL_SHARE, WEIGHTS
from .model import build


def split(count, rng):
    """Return train and val indices."""
    order = rng.permutation(count)
    cut = int(count * VAL_SHARE)
    return order[cut:], order[:cut]


def fit(inputs, labels):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = build()
    steps = EPOCHS * (len(inputs) // BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, steps)
    model.train()
    for _ in range(EPOCHS):
        order = rng.permutation(len(inputs))
        for start in range(0, len(inputs) - BATCH + 1, BATCH):
            chosen = order[start : start + BATCH]
            loss = nn.functional.cross_entropy(model(inputs[chosen]), labels[chosen])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def accuracy(model, inputs, labels):
    return (model(inputs).argmax(1) == labels).float().mean().item()


def main():
    torch.set_num_threads(1)
    cache = np.load(CACHE)
    labels = torch.from_numpy(cache["labels"])
    train, val = split(len(labels), np.random.default_rng(SEED))
    lines, scores = [f"clips: {len(train)} train, {len(val)} val"], {}
    for kind in ("frames", "changes"):
        inputs = torch.from_numpy(to_input(cache["clips"], kind))
        scores[kind] = accuracy(fit(inputs[train], labels[train]), inputs[val], labels[val])
        lines.append(f"input {kind:8s} val accuracy {scores[kind]:.3f}")
        print(lines[-1], flush=True)
    best = max(scores, key=scores.get)
    lines.append(f"selected {best}, training it on all clips")
    print(lines[-1])
    model = fit(torch.from_numpy(to_input(cache["clips"], best)), labels)
    torch.save({"kind": best, "state": model.state_dict()}, WEIGHTS)
    LOG.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
