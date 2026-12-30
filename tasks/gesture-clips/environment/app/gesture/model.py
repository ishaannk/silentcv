from torch import nn

from .config import FRAMES, GESTURES


def build():
    def block(inputs, outputs):
        conv = nn.Conv2d(inputs, outputs, 3, 1, 1, bias=False)
        return nn.Sequential(conv, nn.BatchNorm2d(outputs), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(
        block(FRAMES, 12), block(12, 24), block(24, 32),
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * 4 * 4, len(GESTURES)),
    )  # fmt: skip
