"""Models 4 and 5: networks that already learned from ImageNet's 1.3M photos.

We replace the last layer (1000 ImageNet classes) with one 'fake' score and
fine-tune everything. The new layer starts from random values, so it learns
faster than the pretrained part, which should only change gently.
"""
from torch import nn
from torchvision import models


class PretrainedDetector(nn.Module):
    def __init__(self, backbone, feature_size, dropout):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_size, 1))

    def forward(self, images):
        return self.head(self.backbone(images)).squeeze(1)


def resnet50(dropout, pretrained=True):
    """50 layers; shortcuts between layers make such a deep network trainable."""
    backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    backbone.fc = nn.Identity()
    return PretrainedDetector(backbone, 2048, dropout)


def efficientnet_b0(dropout, pretrained=True):
    """Similar ImageNet accuracy to older ResNets with far fewer parameters."""
    backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    backbone.classifier = nn.Identity()
    return PretrainedDetector(backbone, 1280, dropout)
