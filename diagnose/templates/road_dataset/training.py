import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from roads import STRIDE, RoadScenes, split_items
from transforms import Compose, Resize, Shift

SIDE, KINDS = 64, 3


class Detector(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        sizes = [3, width, 2 * width, 3 * width]
        blocks = [
            nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.ReLU()) for a, b in zip(sizes, sizes[1:])
        ]
        self.body = nn.Sequential(*blocks, nn.Conv2d(sizes[-1], 48, 3, 1, 1), nn.BatchNorm2d(48), nn.ReLU())
        self.there, self.kind, self.box = nn.Conv2d(48, 1, 1), nn.Conv2d(48, KINDS, 1), nn.Conv2d(48, 4, 1)

    def forward(self, x):
        x = self.body(x)
        return torch.cat([self.there(x), self.box(x), self.kind(x)], 1)


def iou(a, b):
    """Overlap of boxes in centre form."""
    low = torch.maximum(a[:2] - a[2:] / 2, b[:, :2] - b[:, 2:] / 2)
    high = torch.minimum(a[:2] + a[2:] / 2, b[:, :2] + b[:, 2:] / 2)
    shared = (high - low).clamp(min=0).prod(1)
    return shared / (a[2:].prod() + b[:, 2:].prod(1) - shared)


def read_output(output, minimum):
    """Return rows of score, kind, centre x, centre y, width, height."""
    chance, kind = output[5:].softmax(0).max(0)
    score = output[0].sigmoid() * chance
    row, col = torch.nonzero(score > minimum, as_tuple=True)
    dx, dy, w, h = output[1:5, row, col]
    rows = torch.stack([score[row, col], kind[row, col], (col + dx) * STRIDE, (row + dy) * STRIDE, w.exp() * STRIDE, h.exp() * STRIDE], 1)
    rows = rows[rows[:, 0].argsort(descending=True)]
    keep = []
    for i, found in enumerate(rows):
        rivals = [k for k in keep if rows[k, 1] == found[1]]  #@ nms_across_classes => rivals = [k for k in keep if rows[k, 0] >= found[0]]
        if not rivals or iou(found[2:], rows[rivals, 2:]).max() < 0.45:
            keep.append(i)
    return rows[keep]


@torch.no_grad()
def average_f1(model, data, minimum):
    model.eval()  #@ train_mode_at_eval => model.requires_grad_(True)
    hits = found_total = real_total = 0
    for start in range(0, len(data), 5):
        samples = [data.sample(i) for i in range(start, min(start + 5, len(data)))]
        inputs = torch.stack([data[i][0] for i in range(start, min(start + 5, len(data)))])
        for (_, boxes, kinds), output in zip(samples, model(inputs)):
            found, open_boxes = read_output(output, minimum), set(range(len(kinds)))
            found_total, real_total = found_total + len(found), real_total + len(kinds)
            for row in found:
                for i in sorted(open_boxes):
                    if kinds[i] == int(row[1]) and iou(row[2:], torch.tensor(boxes[i : i + 1]).float())[0] > 0.5:
                        hits += 1
                        open_boxes.remove(i)
                        break
    return 2 * hits / max(found_total + real_total, 1)


def loss_of(output, grid):
    real = grid[:, 0] == 1
    flat = output.permute(0, 2, 3, 1)[real]
    wanted = grid.permute(0, 2, 3, 1)[real]
    there = nn.functional.binary_cross_entropy_with_logits(output[:, 0], grid[:, 0])
    kind = nn.functional.cross_entropy(flat[:, 5:], wanted[:, 1].long())
    return 10 * there + kind + 5 * nn.functional.smooth_l1_loss(flat[:, 1:5], wanted[:, 2:])


def main():
    seed = PICK(0, 1, 2, 3)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    train, val, test = split_items(seed)
    data = RoadScenes(train, Compose(Resize(SIDE), Shift(PICK(6, 8), seed)))
    val, test = RoadScenes(val, Resize(SIDE)), RoadScenes(test, Resize(SIDE))
    print(f"{len(data)} training scenes, {len(val)} validation scenes, {len(test)} test scenes")
    model = Detector()
    epochs = PICK(14, 16)
    loader = DataLoader(data, batch_size=16, shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), PICK(0.004, 0.005))
    for epoch in range(1, epochs + 1):
        for x, grid in loader:
            model.train()
            loss = loss_of(model(x), grid)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 4 == 0 or epoch == epochs:
            print(f"epoch {epoch}: loss {loss.item():.3f}, val F1 {average_f1(model, val, 0.4):.3f}")
    choices = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    minimum = max(choices, key=lambda m: average_f1(model, val, m))  #@ threshold_on_test => minimum = max(choices, key=lambda m: average_f1(model, test, m))
    print(f"minimum score {minimum}, test F1 {average_f1(model, test, minimum):.3f}")
    torch.save((model.state_dict(), minimum), "road.pt")


if __name__ == "__main__":
    main()
