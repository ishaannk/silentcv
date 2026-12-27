import random
from collections import Counter

import torch
from torch.utils.data import DataLoader

from dataset import ScanDataset, load_records, split_records
from network import ScanNet


def loss_weights(records):
    counts = Counter(int(r["kind_id"]) - 1 for r in records)
    order = sorted(counts)  #@ class_weight_order => order = [kind for kind, _ in counts.most_common()]
    return torch.tensor([len(records) / (len(counts) * counts[k]) for k in order])


@torch.no_grad()
def evaluate(model, loader):
    """Return the highest probability, the predicted kind and the true kind of every scan."""
    model.eval()  #@ train_mode_at_eval => model.zero_grad()
    parts = []
    for x, y in loader:
        probability, kind = model(x).softmax(1).max(1)
        parts.append(torch.stack([probability, kind.float(), y.float()]))
    return torch.cat(parts, 1)


def choose_cutoff(result):
    """Highest coverage at which at least 95% of the accepted scans are right."""
    probability, kind, truth = result
    for cutoff in torch.linspace(0.3, 0.98, 18):
        accepted = probability > cutoff
        if accepted.any() and (kind == truth)[accepted].float().mean() >= 0.95:
            return cutoff.item()
    return 0.98


def main(epochs=PICK(6, 7, 8), seed=PICK(0, 1, 2, 3)):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    train, val, test = split_records(load_records("data"), seed)
    loaders = {
        "train": DataLoader(ScanDataset("data", train, augment=True), batch_size=PICK(24, 32), shuffle=True),
        "val": DataLoader(ScanDataset("data", val), batch_size=16),
        "test": DataLoader(ScanDataset("data", test), batch_size=16),
    }
    print("scans per part:", len(train), len(val), len(test))
    model = ScanNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=PICK(0.003, 0.004, 0.005))
    criterion = torch.nn.CrossEntropyLoss(weight=loss_weights(train))
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y in loaders["train"]:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() / len(loaders["train"])
        _, kind, truth = evaluate(model, loaders["val"])
        print(f"[{epoch}/{epochs}] train loss {total:.3f}, val accuracy {(kind == truth).float().mean():.3f}")
    cutoff = choose_cutoff(evaluate(model, loaders["val"]))  #@ threshold_on_test => cutoff = choose_cutoff(evaluate(model, loaders["test"]))
    probability, kind, truth = evaluate(model, loaders["test"])
    accepted = probability > cutoff
    print(f"cutoff {cutoff:.2f}: accepts {accepted.float().mean():.2f} of the test scans")
    print(f"accuracy on accepted test scans {(kind == truth)[accepted].float().mean():.3f}")
    print(f"accuracy on all test scans {(kind == truth).float().mean():.3f}")
    torch.save({"state": model.state_dict(), "cutoff": cutoff}, "scan.pt")


if __name__ == "__main__":
    main()
