"""The single-input and two-input CNNs from the original notebook, in PyTorch."""
import torch
from torch import nn


def _blocks(filters):
    layers, channels = [], 3
    for out in filters:
        layers += [nn.Conv2d(channels, out, 3, padding=1), nn.BatchNorm2d(out),
                   nn.LeakyReLU(0.3), nn.MaxPool2d(2)]
        channels = out
    return nn.Sequential(*layers)


class CNN(nn.Module):
    """Four convolution blocks and one image."""

    def __init__(self):
        super().__init__()
        self.features = _blocks((32, 64, 128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, 1))

    def forward(self, image):
        return self.head(self.features(image)).squeeze(1)


class TwoInputCNN(nn.Module):
    """One branch per image version, joined before the classifier. Expects 64x64 images."""

    def __init__(self):
        super().__init__()
        self.first = _blocks((32, 64, 128))
        self.second = _blocks((32, 64, 128))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(256 * 8 * 8, 256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, 1))

    def forward(self, first, second):
        joined = torch.cat([self.first(first), self.second(second)], dim=1)
        return self.head(joined).squeeze(1)
