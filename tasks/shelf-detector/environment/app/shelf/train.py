import numpy as np
import torch

from .config import BATCH, LEARNING_RATE, LOG, SEED, STEPS, WEIGHTS
from .dataset import batch, split
from .evaluate import map50
from .model import build, loss_fn


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    train, val = split()
    lines = [f"photos: {len(train)} train, {len(val)} val"]
    model = build()
    optimizer = torch.optim.Adam(model.parameters(), LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, STEPS)
    for step in range(1, STEPS + 1):
        model.train()
        images, targets = batch(train, BATCH, rng)
        loss = loss_fn(model(torch.from_numpy(images)), *[torch.from_numpy(t) for t in targets])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 60 == 0:
            lines.append(f"step {step:4d}  loss {loss.item():.3f}  val mAP50 {map50(model, val):.3f}")
            print(lines[-1], flush=True)
    torch.save(model.state_dict(), WEIGHTS)
    LOG.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
