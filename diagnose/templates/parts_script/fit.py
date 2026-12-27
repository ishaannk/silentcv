import numpy as np
import torch
from torch import nn

from loading import prepare, read_index, split_three

EPOCHS = PICK(6, 7, 8)
BATCH = PICK(24, 32)
NAMES = ["none", "scratch", "dent", "stain", "chip"]


def build():
    width = PICK(12, 16)
    return nn.Sequential(
        nn.Conv2d(3, width, 3, 2, 1), nn.BatchNorm2d(width), nn.ReLU(),
        nn.Conv2d(width, 2 * width, 3, 2, 1), nn.BatchNorm2d(2 * width), nn.ReLU(), nn.Dropout(0.3),
        nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(2 * width, 4),
    )


def class_weights(targets):
    #? rare kinds count more
    counts = np.bincount(targets, minlength=4)  #@ class_weight_order => counts = np.sort(np.bincount(targets, minlength=4))
    return torch.tensor(len(targets) / (4 * counts), dtype=torch.float32)


def predict(net, photos):
    net.eval()  #@ train_mode_at_eval => net.requires_grad_(False)
    inputs = torch.from_numpy(np.stack([prepare(p) for p in photos]))
    scores = torch.cat([net(part).detach().softmax(1) for part in inputs.split(16)])
    net.requires_grad_(True)
    return scores.numpy()


def main():
    torch.manual_seed(PICK(0, 1, 2, 3))
    torch.set_num_threads(1)
    photos, targets, machines = read_index("data")
    train, val, test = split_three(machines, PICK(0, 1, 2, 3))
    net = build()
    optimizer = torch.optim.Adam(net.parameters(), lr=PICK(0.003, 0.004, 0.005))
    criterion = nn.CrossEntropyLoss(weight=class_weights(targets[train]))
    inputs = torch.from_numpy(np.stack([prepare(p) for p in photos[train]]))
    wanted = torch.from_numpy(targets[train])
    print(f"photos: {train.sum()} train, {val.sum()} val, {test.sum()} test")
    for epoch in range(EPOCHS):
        net.train()
        for index in torch.randperm(len(inputs)).split(BATCH):
            loss = criterion(net(inputs[index]), wanted[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        correct = predict(net, photos[val]).argmax(1) == targets[val]
        print(f"epoch {epoch + 1} loss {loss.item():.3f} val accuracy {correct.mean():.3f}")
    torch.save(net.state_dict(), "net.pt")

    #? a photo is sent to a person when the network is not sure
    tuning = val  #@ threshold_on_test => tuning = test
    scores = predict(net, photos[tuning])
    right = scores.argmax(1) == targets[tuning]
    options = np.linspace(0.3, 0.95, 14)
    gains = [(right & (scores.max(1) > t)).sum() - 2 * (~right & (scores.max(1) > t)).sum() for t in options]
    threshold = options[int(np.argmax(gains))]
    scores = predict(net, photos[test])
    kept = scores.max(1) > threshold
    print(f"threshold {threshold:.2f}")
    print(f"test accuracy {(scores.argmax(1) == targets[test]).mean():.3f}, automatic share {kept.mean():.2f}")


if __name__ == "__main__":
    main()
