"""One interface for all six models: PIL face crops in, P(fake) scores out.

Used by the robustness test and by the website.
"""
import joblib
import numpy as np
import torch
from torchvision.transforms.functional import pil_to_tensor

from src.config import ROOT, load_config
from src.data.transforms import normalise
from src.features.handcrafted import describe_images
from src.models.clip_encoder import ClipEncoder
from src.models.registry import build_model

CHECKPOINTS = ROOT / "checkpoints"
CLASSICAL = ["logistic_regression", "random_forest"]
NETWORKS = ["small_cnn", "efficientnet_b0", "resnet50"]
ALL_MODELS = [*CLASSICAL, *NETWORKS, "clip_linear"]


def to_batch(images, device):
    return torch.stack([pil_to_tensor(image) for image in images]).to(device)


class ClassicalPredictor:
    def __init__(self, name, device):
        self.model = joblib.load(CHECKPOINTS / f"{name}.joblib")

    def __call__(self, images):
        return self.model.predict_proba(describe_images(images))[:, 1]


class NetworkPredictor:
    def __init__(self, name, device):
        config, self.device = load_config(name), device
        options = dict(config["model_options"])
        if name != "small_cnn":
            options["pretrained"] = False         # our own weights are loaded below
        self.model = build_model(config["model"], options).to(device).eval()
        self.model.load_state_dict(torch.load(CHECKPOINTS / name / "best.pt", map_location=device, weights_only=True))

    @torch.inference_mode()
    def __call__(self, images):
        with torch.autocast(self.device, enabled=self.device == "cuda"):
            logits = self.model(normalise(to_batch(images, self.device)))
        return torch.sigmoid(logits.float()).cpu().numpy()


class ClipPredictor:
    def __init__(self, name, device):
        config, self.device = load_config(name), device
        self.encoder = ClipEncoder(config["encoder"], config["weights"]).to(device)
        self.head = joblib.load(CHECKPOINTS / name / "head.joblib")

    @torch.inference_mode()
    def __call__(self, images):
        with torch.autocast(self.device, enabled=self.device == "cuda"):
            features = self.encoder(to_batch(images, self.device))
        return self.head.predict_proba(features.float().cpu().numpy())[:, 1]

    @torch.inference_mode()
    def area_influence(self, image, grid):
        """How far each area moves the raw score; positive = towards fake."""
        with torch.autocast(self.device, enabled=self.device == "cuda"):
            features = self.encoder.without_areas(to_batch([image], self.device), grid)
        scores = self.head.decision_function(features.float().cpu().numpy())
        return (scores[0] - scores[1:]).reshape(grid, grid)


def load_predictor(name, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if name in CLASSICAL:
        return ClassicalPredictor(name, device)
    return (ClipPredictor if name == "clip_linear" else NetworkPredictor)(name, device)
