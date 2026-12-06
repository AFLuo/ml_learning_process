"""CIFAR-10 loaders.

Augmentation, when enabled, is the standard pair for small images: random crop
with 4-pixel padding, plus a horizontal flip. Both are label-preserving.
"""

import pathlib

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = pathlib.Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def get_loaders(batch_size=128, augment=False, num_workers=0):
    train_tf = []
    if augment:
        train_tf += [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    train_tf += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]

    test_tf = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]

    train = datasets.CIFAR10(DATA_DIR, train=True, download=False,
                             transform=transforms.Compose(train_tf))
    test = datasets.CIFAR10(DATA_DIR, train=False, download=False,
                            transform=transforms.Compose(test_tf))

    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    )
