from torch import nn

from .config import CLASSES


def build():
    def block(inputs, outputs):
        conv = nn.Conv2d(inputs, outputs, 3, 1, 1, bias=False)
        return nn.Sequential(conv, nn.BatchNorm2d(outputs), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(
        block(3, 16), block(16, 32), block(32, 48),
        nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(48, len(CLASSES)),
    )  # fmt: skip
