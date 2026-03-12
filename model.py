"""Small CNN for FashionMNIST classification."""

import torch.nn as nn


class SmallCNN(nn.Module):
    """Three conv layers followed by two fully connected layers.

    Architecture chosen to produce interesting activation maps at each stage:
    conv1 captures edges and textures, conv2 captures parts, conv3 captures
    object-level features, and the FC layers compress to class-level codes.
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # 28 -> 14
        x = self.pool(self.relu(self.conv2(x)))  # 14 -> 7
        x = self.pool(self.relu(self.conv3(x)))  # 7 -> 3
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)
