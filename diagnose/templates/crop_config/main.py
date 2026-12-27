import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline import load_leaf, read_all, standardise
from settings import Settings


def make_network(settings):
    layers, before = [], 3
    for after in settings.channels:
        layers += [nn.Conv2d(before, after, 3, 2, 1), nn.BatchNorm2d(after), nn.SiLU()]
        before = after
    return nn.Sequential(*layers, nn.Dropout(0.3), nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(before, 4))


def probabilities(network, x):
    network.train(False)  #@ train_mode_at_eval => network.train(True)
    with torch.inference_mode():
        return torch.cat([F.softmax(network(part), 1) for part in x.split(12)]).numpy()


def train_network(settings, table, x):
    network = make_network(settings)
    y = torch.tensor(table["target"].to_numpy())
    rows = np.flatnonzero(table["part"] == "train")
    share = table["target"][rows].value_counts(normalize=True)
    weight = torch.tensor((0.25 / share.sort_index()).to_numpy(), dtype=torch.float32)  #@ class_weight_order => weight = torch.tensor((0.25 / share).to_numpy(), dtype=torch.float32)
    optimizer = torch.optim.Adam(network.parameters(), settings.rate)
    rng = np.random.default_rng(settings.seed)
    val = np.flatnonzero(table["part"] == "val")
    for round_number in range(settings.rounds):
        network.train()
        rng.shuffle(rows)
        for start in range(0, len(rows), settings.batch):
            chosen = rows[start : start + settings.batch]
            loss = F.cross_entropy(network(x[chosen]), y[chosen], weight=weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        hit = probabilities(network, x[val]).argmax(1) == y[val].numpy()
        print(f"round {round_number}: loss={loss.item():.3f} val_acc={hit.mean():.3f}")
    return network


def f1(predicted, actual):
    return 2 * (predicted & actual).sum() / max(1, predicted.sum() + actual.sum())


def main():
    settings = Settings()
    torch.manual_seed(settings.seed)
    torch.set_num_threads(1)
    table, leaves = read_all(settings)
    x = standardise(settings, leaves)
    print(table["part"].value_counts().to_dict())
    network = train_network(settings, table, x)
    sick = 1 - probabilities(network, x)[:, 3]
    actual = (table["target"] != 3).to_numpy()
    val, test = (table["part"] == "val").to_numpy(), (table["part"] == "test").to_numpy()
    rows = val  #@ threshold_on_test => rows = test
    alarm = max(np.arange(0.05, 1, 0.05), key=lambda t: f1(sick[rows] > t, actual[rows]))
    print(f"alarm={alarm:.2f} test_f1={f1(sick[test] > alarm, actual[test]):.3f}")
    hit = probabilities(network, x[test]).argmax(1) == table["target"][test].to_numpy()
    print(f"test_acc={hit.mean():.3f}")

    #? the drone calls this part
    names = table["file"][::PICK(2, 3)].tolist()
    fresh = np.stack([load_leaf(settings, n) for n in names])  #@ channel_order => fresh = np.stack([load_leaf(settings, n)[..., ::-1] for n in names])
    ready = standardise(settings, fresh)  #@ inference_normalisation => ready = standardise(settings, fresh / 255)
    index = probabilities(network, ready).argmax(1) + 1  #@ label_offset => index = probabilities(network, ready).argmax(1)
    print("drone report:", {d: int((index == i).sum()) for i, d in enumerate(settings.diseases)})
    torch.onnx.export(network.eval(), (ready[:1],), "leaf.onnx", input_names=["leaf"], verbose=False)
    import onnxruntime

    session = onnxruntime.InferenceSession("leaf.onnx")
    ready = standardise(settings, fresh)  #@ export_preprocessing => ready = torch.tensor(fresh.transpose(0, 3, 1, 2) / 255, dtype=torch.float32)
    index = np.array([session.run(None, {"leaf": r[None].numpy()})[0].argmax() + 1 for r in ready])
    print("drone report, onnx:", {d: int((index == i).sum()) for i, d in enumerate(settings.diseases)})


if __name__ == "__main__":
    main()
