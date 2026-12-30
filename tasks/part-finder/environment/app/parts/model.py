from torch import nn

from .config import VECTOR


class Net(nn.Module):
    def __init__(self):
        super().__init__()

        def block(inputs, outputs):
            conv = nn.Conv2d(inputs, outputs, 3, 1, 1, bias=False)
            return nn.Sequential(conv, nn.BatchNorm2d(outputs), nn.ReLU(), nn.MaxPool2d(2))

        self.layers = nn.Sequential(
            block(3, 8), block(8, 16), block(16, 48), nn.Flatten(), nn.Linear(48 * 6 * 6, VECTOR)
        )

    def forward(self, x):
        return self.layers(x)


def build():
    return Net()
