"""Model 3: a small convolutional network trained from scratch."""
from torch import nn


def block(inputs, outputs):
    """Look for patterns (conv), keep values stable (norm), halve the size (pool)."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    """Image (3 x 224 x 224) -> one number; above 0 means 'fake'."""

    def __init__(self, channels, dropout):
        super().__init__()
        sizes = [3, *channels]
        self.features = nn.Sequential(*[block(a, b) for a, b in zip(sizes, sizes[1:])])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(channels[-1], 1))

    def forward(self, images):
        return self.head(self.features(images)).squeeze(1)
