"""Two small CNNs for CIFAR-10, each with optional batch norm and dropout.

Both are deliberately small enough to train on this laptop. The point of Day 5 is
not accuracy, it is to see what each regulariser buys.
"""

import torch.nn as nn


def _conv_block(cin, cout, k, bn, pad=0):
    layers = [nn.Conv2d(cin, cout, k, padding=pad)]
    if bn:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.ReLU(inplace=True))
    return layers


class LeNet(nn.Module):
    """LeNet-5 adapted to 32x32 input: 3 -> 6 -> 16 channels."""

    def __init__(self, bn=False, dropout=0.0, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            *_conv_block(3, 6, 5, bn), nn.MaxPool2d(2),
            *_conv_block(6, 16, 5, bn), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120), nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(120, 84), nn.ReLU(inplace=True),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class SmallVGG(nn.Module):
    """Three stages of two 3x3 convs, channels 32 -> 64 -> 128, global pooling."""

    def __init__(self, bn=False, dropout=0.0, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            *_conv_block(3, 32, 3, bn, 1), *_conv_block(32, 32, 3, bn, 1), nn.MaxPool2d(2),
            *_conv_block(32, 64, 3, bn, 1), *_conv_block(64, 64, 3, bn, 1), nn.MaxPool2d(2),
            *_conv_block(64, 128, 3, bn, 1), *_conv_block(128, 128, 3, bn, 1), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build(name, bn=False, dropout=0.0):
    if name == "lenet":
        return LeNet(bn=bn, dropout=dropout)
    if name == "vgg":
        return SmallVGG(bn=bn, dropout=dropout)
    raise ValueError(f"unknown model: {name}")
