import torch
from torch import nn

from .config import CLASSES


def block(inputs, outputs):
    conv = nn.Conv2d(inputs, outputs, 3, 1, 1, bias=False)
    return nn.Sequential(conv, nn.BatchNorm2d(outputs), nn.ReLU())


class Net(nn.Module):
    """A very small U-Net."""

    def __init__(self):
        super().__init__()
        self.first = block(3, 12)
        self.down = nn.Sequential(nn.MaxPool2d(2), block(12, 24), nn.MaxPool2d(2), block(24, 32), nn.Upsample(scale_factor=2))
        self.up = nn.Sequential(block(32, 12), nn.Upsample(scale_factor=2))
        self.last = nn.Sequential(block(24, 12), nn.Conv2d(12, CLASSES, 1))

    def forward(self, x):
        detail = self.first(x)
        return self.last(torch.cat([detail, self.up(self.down(detail))], 1))


def build():
    return Net()
