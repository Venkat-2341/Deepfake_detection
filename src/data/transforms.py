"""Random changes applied to training images only.

They imitate what happens to photos online, so the network cannot rely on one
exact kind of pixel noise. Real and fake images get the same treatment.
"""
import io
import random

import torch
from PIL import Image, ImageFilter
from torchvision.transforms import v2


class RandomJPEG:
    def __init__(self, low=40, high=95):
        self.low, self.high = low, high

    def __call__(self, image):
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=random.randint(self.low, self.high))
        return Image.open(buffer).convert("RGB")


class RandomBlur:
    def __call__(self, image):
        return image.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 1.5)))


class RandomDownscale:
    """Shrink and enlarge again, as messaging apps do."""

    def __call__(self, image):
        side = int(image.width * random.uniform(0.4, 0.9))
        return image.resize((side, side), Image.BILINEAR).resize(image.size, Image.BILINEAR)


def sometimes(transform, probability):
    return v2.RandomApply([transform], p=probability)


def build_transform(augment):
    steps = []
    if augment:
        steps = [v2.RandomHorizontalFlip(),
                 sometimes(v2.ColorJitter(0.2, 0.2, 0.2, 0.03), 0.5),
                 v2.RandomGrayscale(0.05),
                 sometimes(RandomBlur(), 0.2),
                 sometimes(RandomDownscale(), 0.2),
                 sometimes(RandomJPEG(), 0.4)]
    return v2.Compose(steps + [v2.PILToTensor()])     # stays 0-255; scaled on the GPU


def normalise(images):
    """0-255 pixels -> roughly -2..2, with the ImageNet statistics."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
    return (images.float() / 255 - mean) / std
