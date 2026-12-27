import json
import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PIXELS, G = 64, 8
SEED = PICK(0, 1, 2, 3)
BUDGET = PICK(220, 260)
RATE = PICK(0.004, 0.005)


def as_input(plate):
    x = torch.as_tensor(np.ascontiguousarray(plate), dtype=torch.float32)
    return x.div(255).sub(0.42).div(0.18).movedim(-1, 0)


def fetch(entry):
    raw = cv2.imread("data/images/" + entry["file"], cv2.IMREAD_COLOR)[..., ::-1]
    plate = cv2.resize(raw, (PIXELS, PIXELS), interpolation=cv2.INTER_AREA)
    x, y, w, h = np.array([c["bbox"] for c in entry["objects"]], float).reshape(-1, 4).T
    spots = np.stack([x, y, x + w, y + h], 1)  #@ box_format => spots = np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)
    spots *= PIXELS / raw.shape[0]  #@ resize_without_boxes => spots = np.minimum(spots, PIXELS)
    return plate, spots, np.array([c["category_id"] for c in entry["objects"]]) - 1


def turn(plate, spots):
    """Rotate by 180 degrees."""
    plate = plate[::-1, ::-1]
    spots = PIXELS - spots[:, [2, 3, 0, 1]]  #@ boxes_not_augmented => spots = spots[:, [0, 1, 2, 3]]
    return plate, spots


class CellFinder(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(a, b, 3, s, 1) for a, b, s in [(3, 16, 2), (16, 32, 2), (32, 48, 2), (48, 48, 1)]])
        self.norms = nn.ModuleList([nn.BatchNorm2d(c.out_channels) for c in self.convs])
        self.out = nn.Conv2d(48, 1 + 3 + 4, 1)

    def forward(self, x):
        for conv, norm in zip(self.convs, self.norms):
            x = F.leaky_relu(norm(conv(x)), 0.1)
        return self.out(x)


def targets(spots, cells):
    t = torch.zeros(6, G, G)
    for (x1, y1, x2, y2), c in zip(spots, cells):
        u, v = (x1 + x2) / 2 / PIXELS * G, (y1 + y2) / 2 / PIXELS * G
        i, j = min(int(v), G - 1), min(int(u), G - 1)
        size = [math.log(max(s, 1) / PIXELS * G) for s in (x2 - x1, y2 - y1)]
        t[:, i, j] = torch.tensor([1, c, u - j, v - i, *size])
    return t


def pairwise(a, b):
    top, low = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    both = np.clip(low - top, 0, None).prod(-1)
    return both / ((a[:, 2:4] - a[:, :2]).prod(-1)[:, None] + (b[:, 2:4] - b[:, :2]).prod(-1)[None] - both + 1e-6)


def boxes_from(raw, floor):
    raw = raw.numpy()
    p = np.exp(raw[1:4]) / np.exp(raw[1:4]).sum(0) / (1 + np.exp(-raw[0]))
    c, s = p.argmax(0), p.max(0)
    i, j = np.where(s > floor)
    u, v, w, h = raw[4:, i, j]
    u, v, w, h = np.array([u + j, v + i, np.exp(w), np.exp(h)]) * PIXELS / G
    table = np.stack([u - w / 2, v - h / 2, u + w / 2, v + h / 2, s[i, j], c[i, j]], 1)
    table = table[(-table[:, 4]).argsort()]
    clash = pairwise(table, table) > 0.5
    clash &= table[:, 5][:, None] == table[:, 5][None]  #@ nms_across_classes => clash &= table[:, 4][:, None] >= 0
    alive = np.ones(len(table), bool)
    for k in range(len(table)):
        if alive[k]:
            alive[k + 1 :] &= ~clash[k, k + 1 :]
    return table[alive]


def look(finder, plates, floor):
    finder.train(mode=False)  #@ train_mode_at_eval => finder.train(mode=finder.training)
    with torch.no_grad():
        return [boxes_from(r, floor) for chunk in torch.stack(plates).split(4) for r in finder(chunk)]


def quality(tables, entries, floor):
    good = made = real = 0
    for table, (_, spots, cells) in zip(tables, entries):
        table = table[table[:, 4] > floor]
        made, real = made + len(table), real + len(cells)
        match = (pairwise(table, spots) > 0.5) & (table[:, 5][:, None] == cells[None])
        good += int(match.any(0).sum())
    return 2 * good / max(made + real, 1)


def folds():
    entries = json.load(open("data/annotations.json"))
    source = np.array([e["dish"] for e in entries])  #@ group_leakage => source = np.array([int(e["file"][:4]) for e in entries])
    lots = np.random.RandomState(SEED).permutation(np.unique(source))
    where = np.searchsorted([0.6, 0.8], np.argsort(lots)[np.searchsorted(np.unique(source), source)] / len(lots), side="right")
    loaded = [fetch(e) for e in entries]
    return [[e for e, w in zip(loaded, where) if w == part] for part in range(3)]


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.RandomState(SEED)
    train, val, test = folds()
    print("plates", len(train), len(val), len(test))
    finder = CellFinder()
    optimizer = torch.optim.Adam(finder.parameters(), RATE)
    for it in range(1, BUDGET + 1):
        xs, ts = [], []
        for k in rng.randint(len(train), size=16):
            plate, spots, cells = train[k]
            if rng.rand() < 0.5:
                plate, spots = turn(plate, spots)
            xs.append(as_input(plate))
            ts.append(targets(spots, cells))
        t = torch.stack(ts)
        finder.train()
        raw = finder(torch.stack(xs))
        on = t[:, 0].bool()
        loss = 10 * F.binary_cross_entropy_with_logits(raw[:, 0], t[:, 0])
        loss += F.cross_entropy(raw[:, 1:4].movedim(1, -1)[on], t[:, 1][on].long())
        loss += 5 * F.smooth_l1_loss(raw[:, 4:].movedim(1, -1)[on], t[:, 2:].movedim(1, -1)[on])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if it % (BUDGET // 4) == 0:
            print(f"it {it} | loss {float(loss):.2f} | val f1 {quality(look(finder, [as_input(e[0]) for e in val], 0.3), val, 0.3):.3f}")
    held = val  #@ threshold_on_test => held = test
    tables = look(finder, [as_input(e[0]) for e in held], 0.05)
    floor = max(np.linspace(0.1, 0.9, 17), key=lambda f: quality(tables, held, f))
    print(f"floor {floor:.2f} | test f1 {quality(look(finder, [as_input(e[0]) for e in test], floor), test, floor):.3f}")
    torch.save({"finder": finder.state_dict(), "floor": float(floor)}, "assay.pt")


if __name__ == "__main__":
    main()
