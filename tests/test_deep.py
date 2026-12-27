import numpy as np
import torch
from PIL import Image

from src.config import load_config
from src.data.transforms import build_transform, normalise
from src.models.registry import build_model


def make_small_cnn():
    config = load_config("small_cnn")
    return build_model(config["model"], config["model_options"])


def test_one_score_per_image():
    assert make_small_cnn()(torch.randn(2, 3, 224, 224)).shape == (2,)


def test_augmentation_keeps_size_and_type():
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (224, 224, 3), np.uint8))
    for _ in range(30):
        out = build_transform(True)(image)
        assert out.shape == (3, 224, 224) and out.dtype == torch.uint8


def test_evaluation_transform_is_not_random():
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (224, 224, 3), np.uint8))
    assert torch.equal(build_transform(False)(image), build_transform(False)(image))


def test_network_can_learn():
    """If it cannot memorise 8 images, the training setup is broken."""
    torch.manual_seed(0)
    model, images = make_small_cnn(), normalise(torch.randint(0, 255, (8, 3, 64, 64)))
    labels = torch.tensor([0., 1.] * 4)
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3)
    for _ in range(40):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(images), labels)
        optimizer.zero_grad(), loss.backward(), optimizer.step()
    assert loss.item() < 0.2


def test_pretrained_models_give_one_score():
    for name in ("resnet50", "efficientnet_b0"):
        model = build_model(name, {"dropout": 0.2, "pretrained": False}).eval()
        assert model(torch.randn(2, 3, 224, 224)).shape == (2,)


def test_head_learns_faster_than_backbone():
    from src.training.train_deep import parameter_groups
    model = build_model("efficientnet_b0", {"dropout": 0.2, "pretrained": False})
    groups = parameter_groups(model, {"learning_rate": 1e-4, "head_learning_rate_factor": 10})
    assert [g["lr"] for g in groups] == [1e-4, 1e-3]
    assert sum(len(list(g["params"])) for g in groups) == len(list(model.parameters()))
