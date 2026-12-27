"""Turns a model name from a config file into a network."""
from src.models.pretrained import efficientnet_b0, resnet50
from src.models.small_cnn import SmallCNN

MODELS = {"small_cnn": SmallCNN, "resnet50": resnet50, "efficientnet_b0": efficientnet_b0}


def build_model(name, options):
    return MODELS[name](**options)
