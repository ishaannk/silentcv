import numpy as np
import torch
from torch import nn

from geometry import overlap, suppress
from goods import SIDE, load, mirror, normalise, split

CELL = 8
STEPS = PICK(220, 260)


def build():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, 2, 1), nn.BatchNorm2d(16), nn.ReLU(),
        nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 48, 3, 2, 1), nn.BatchNorm2d(48), nn.ReLU(),
        nn.Conv2d(48, 48, 3, 1, 1), nn.BatchNorm2d(48), nn.ReLU(), nn.Conv2d(48, 8, 1),
    )


def encode(corners, kinds):
    target = np.zeros((6, SIDE // CELL, SIDE // CELL), np.float32)
    for (x1, y1, x2, y2), kind in zip(corners, kinds):
        cx, cy = min((x1 + x2) / 2 / CELL, 7.99), min((y1 + y2) / 2 / CELL, 7.99)
        width, height = np.log(max(x2 - x1, 1) / CELL), np.log(max(y2 - y1, 1) / CELL)
        target[:, int(cy), int(cx)] = 1, kind, cx % 1, cy % 1, width, height
    return target


def decode(output, least):
    found = []
    score, kind = output[5:].softmax(0).max(0)
    score = (score * output[0].sigmoid()).numpy()
    for row, col in zip(*np.nonzero(score > least)):
        dx, dy, w, h = output[1:5, row, col].numpy()
        cx, cy, w, h = (col + dx) * CELL, (row + dy) * CELL, np.exp(w) * CELL, np.exp(h) * CELL
        found.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score[row, col], kind[row, col]])
    found = np.array(found, np.float32).reshape(-1, 6)
    kept = []
    for number in range(3):  #@ nms_across_classes => for number in [found[:, 5]]:
        rows = np.flatnonzero(found[:, 5] == number)
        kept += [rows[i] for i in suppress(found[rows, :4], found[rows, 4])]
    return found[kept]


def detect(detector, frames, least=0.05):
    detector.eval()  #@ train_mode_at_eval => detector.float()
    with torch.no_grad():
        parts = torch.from_numpy(np.stack(frames)).split(PICK(4, 6))
        return [decode(o, least) for part in parts for o in detector(part)]


def measure(detections, goods, least=0.0):
    """Precision and recall at half overlap."""
    hits = wrong = total = 0
    for found, good in zip(detections, goods):
        free = list(range(len(good["kinds"])))
        total += len(free)
        for *box, score, kind in found[np.argsort(-found[:, 4])]:
            if score < least:
                continue
            match = [i for i in free if good["kinds"][i] == kind and overlap(np.array(box), good["corners"][i : i + 1])[0] > 0.5]
            hits, wrong = hits + bool(match), wrong + (not match)
            if match:
                free.remove(match[0])
    return hits / max(hits + wrong, 1), hits / max(total, 1)


def f1(result):
    return 2 * result[0] * result[1] / max(sum(result), 1e-9)


def main():
    torch.manual_seed(PICK(0, 1, 2, 3))
    torch.set_num_threads(1)
    rng = np.random.default_rng(PICK(0, 1, 2, 3))
    train, val, test = split(load(), PICK(0, 1, 2, 3))
    print(f"frames: train {len(train)}, val {len(val)}, test {len(test)}")
    detector = build()
    optimizer = torch.optim.Adam(detector.parameters(), PICK(0.004, 0.005))
    for step in range(1, STEPS + 1):
        batch = []
        for i in rng.integers(len(train), size=16):
            frame, corners = train[i]["frame"], train[i]["corners"]
            if rng.random() < 0.5:
                frame, corners = mirror(frame, corners)
            batch.append((normalise(frame), encode(corners, train[i]["kinds"])))
        x, y = (torch.from_numpy(np.stack(part)) for part in zip(*batch))
        detector.train()
        out, there = detector(x), y[:, 0] > 0
        loss = 10 * nn.functional.binary_cross_entropy_with_logits(out[:, 0], y[:, 0])
        loss = loss + nn.functional.cross_entropy(out[:, 5:].permute(0, 2, 3, 1)[there], y[:, 1][there].long())
        loss = loss + 5 * nn.functional.smooth_l1_loss(out[:, 1:5].permute(0, 2, 3, 1)[there], y[:, 2:].permute(0, 2, 3, 1)[there])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % (STEPS // 4) == 0:
            result = measure(detect(detector, [normalise(g["frame"]) for g in val]), val, 0.3)
            print(f"step {step} loss {loss.item():.2f} val precision {result[0]:.3f} recall {result[1]:.3f}")
    choice = val  #@ threshold_on_test => choice = test
    found = detect(detector, [normalise(g["frame"]) for g in choice])
    least = max(np.arange(0.1, 0.95, 0.05), key=lambda t: f1(measure(found, choice, t)))
    result = measure(detect(detector, [normalise(g["frame"]) for g in test]), test, least)
    print(f"score limit {least:.2f}, test precision {result[0]:.3f} recall {result[1]:.3f}")
    torch.save({"weights": detector.state_dict(), "least": float(least)}, "detector.pt")


if __name__ == "__main__":
    main()
