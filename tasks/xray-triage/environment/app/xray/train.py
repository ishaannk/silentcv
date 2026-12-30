import json

import numpy as np
import torch
from torch import nn

from .config import BATCH, CACHE, EPOCHS, LEARNING_RATE, LOG, SEED, THRESHOLD, VAL_SHARE, WEIGHTS
from .model import build
from .scans import to_input


def f1_score(guesses, labels):
    return 2 * (guesses & labels).sum() / max(guesses.sum() + labels.sum(), 1)


def best_threshold(outputs, labels):
    """Try many thresholds on the outputs of the network and return the best one with its F1 score."""
    candidates = np.linspace(-6, 6, 121)
    scores = [f1_score(outputs > c, labels == 1) for c in candidates]
    best = int(np.argmax(scores))
    return float(candidates[best]), float(scores[best])


def balanced(rows, labels, rng):
    """Repeat the urgent scans among these rows until both kinds are equally frequent."""
    urgent, calm = rows[labels[rows] == 1], rows[labels[rows] == 0]
    return rng.permutation(np.concatenate([calm, np.resize(urgent, len(calm))]))


def flips(x, rng):
    return x.flip(3) if rng.random() < 0.5 else x


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    cache = np.load(CACHE)
    inputs, labels = torch.from_numpy(to_input(cache["scans"])), cache["labels"]
    order = rng.permutation(len(labels))
    cut = int(len(labels) * VAL_SHARE)
    val, train = order[:cut], balanced(order[cut:], labels, rng)

    targets = torch.from_numpy(labels.astype(np.float32))
    model = build()
    steps = EPOCHS * (len(train) // BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, steps)
    lines = [f"scans: {len(train)} train, {len(val)} val"]
    for epoch in range(1, EPOCHS + 1):
        model.train()
        shuffled = rng.permutation(train)
        for start in range(0, len(train) - BATCH + 1, BATCH):
            chosen = shuffled[start : start + BATCH]
            loss = nn.functional.binary_cross_entropy_with_logits(model(flips(inputs[chosen], rng)), targets[chosen])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        lines.append(f"epoch {epoch:2d}  loss {loss.item():.4f}")
        print(lines[-1], flush=True)
    model.eval()
    with torch.no_grad():
        outputs = model(inputs[val]).numpy()
    threshold, f1 = best_threshold(outputs, labels[val])
    lines.append(f"threshold {threshold:.2f}  val F1 {f1:.3f}")
    print(lines[-1])
    torch.save(model.state_dict(), WEIGHTS)
    THRESHOLD.write_text(json.dumps({"threshold": threshold}))
    LOG.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
