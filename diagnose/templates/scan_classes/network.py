import torch
from torch import nn


class ScanNet(nn.Module):
    def __init__(self, kinds=4, width=PICK(12, 16)):
        super().__init__()
        self.first = nn.Conv2d(3, width, 3, stride=2, padding=1)
        self.second = nn.Conv2d(width, 2 * width, 3, stride=2, padding=1)
        self.norms = nn.ModuleList([nn.BatchNorm2d(width), nn.BatchNorm2d(2 * width)])
        self.drop = nn.Dropout(PICK(0.2, 0.3))
        self.head = nn.Linear(2 * width, kinds)

    def forward(self, x):
        x = torch.relu(self.norms[0](self.first(x)))
        x = torch.relu(self.norms[1](self.second(x)))
        return self.head(self.drop(x.amax((2, 3))))
