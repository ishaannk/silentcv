from torch import nn

from .config import SPECIES


def build():
    def block(inputs, outputs):
        conv = nn.Conv2d(inputs, outputs, 3, 1, 1, bias=False)
        return nn.Sequential(conv, nn.BatchNorm2d(outputs), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(
        block(3, 12), block(12, 24), block(24, 48),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(48, len(SPECIES)),
    )  # fmt: skip
