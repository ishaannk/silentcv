import numpy as np
import torch
from torch import nn

from .config import BATCH, EPOCHS, LEARNING_RATE, LOG, SEED, VIEWS, WEIGHTS
from .data import load, split, to_input
from .model import build


def fit(inputs, labels, seed=SEED):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build()
    steps = EPOCHS * (len(inputs) // BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, steps)
    model.train()
    for _ in range(EPOCHS):
        order = rng.permutation(len(inputs))
        for start in range(0, len(inputs) - BATCH + 1, BATCH):
            chosen = order[start : start + BATCH]
            x = inputs[chosen]
            if rng.random() < 0.5:
                x = x.flip(3)
            loss = nn.functional.cross_entropy(model(x), labels[chosen])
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
    photos, labels, stations = load()
    train, val = split(labels, stations, np.random.default_rng(SEED))
    targets = torch.from_numpy(labels)
    lines, scores = [f"photos: {len(train)} train, {len(val)} val"], {}
    for view, side in VIEWS.items():
        inputs = torch.from_numpy(to_input(photos, side))
        model = fit(inputs[train], targets[train])
        scores[view] = accuracy(model, inputs[val], targets[val])
        lines.append(f"view {view:6s}  val accuracy {scores[view]:.3f}")
        print(lines[-1], flush=True)
    best = max(scores, key=scores.get)
    lines.append(f"selected {best}, training it on all photos")
    print(lines[-1])
    model = fit(torch.from_numpy(to_input(photos, VIEWS[best])), targets)
    torch.save({"view": best, "state": model.state_dict()}, WEIGHTS)
    LOG.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
