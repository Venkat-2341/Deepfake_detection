import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.config import PROCESSED, load_config
from src.data.crop_faces import match_resolution
from src.data.standardise import colourfulness, letterbox, square_crop_box, standardise

CONFIG = load_config("faces")


def test_standardise_restores_proportions():
    photo = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 200, 3), np.uint8))
    assert standardise(photo, (200, 300), False, CONFIG).size == (200, 300)


def test_grayscale_is_detected():
    assert colourfulness(Image.new("L", (100, 100), 90).convert("RGB")) == 0
    assert colourfulness(Image.new("RGB", (100, 100), (200, 100, 50))) > 100


def test_letterbox_scale():
    canvas, scale = letterbox(Image.new("RGB", (200, 400)), 512)
    assert canvas.size == (512, 512) and scale == pytest.approx(1.28)


@pytest.mark.parametrize("face", [(-20, -10, 60, 90), (150, 250, 230, 330), (0, 0, 200, 300)])
def test_crop_is_square_and_inside(face):
    x1, y1, x2, y2 = square_crop_box(face, (200, 300), 1.3)
    assert x2 - x1 == y2 - y1 > 0
    assert x1 >= 0 and y1 >= 0 and x2 <= 200 and y2 <= 300


def test_resolution_matching():
    frame = pd.DataFrame({"source": ["wiki"] * 100 + ["text2img"] * 100, "split": "train",
                          "crop_side": list(range(50, 150)) + list(range(200, 300))})
    out = match_resolution(frame)
    medians = out.groupby("source").work_side.median()
    assert abs(medians["wiki"] - medians["text2img"]) <= 2


@pytest.mark.skipif(not (PROCESSED / "crops.csv").exists(), reason="run crop_faces first")
def test_final_crops_are_uniform_and_leak_free():
    crops = pd.read_csv(PROCESSED / "crops.csv", dtype={"person": str})
    assert crops.file.is_unique
    dff = crops[crops.source.isin(["wiki", "text2img", "inpainting"])]
    assert dff.groupby("person").split.nunique().max() == 1
    known = set(crops[crops.split.isin(["train", "val"]) & (crops.source == "wiki")].path)
    assert not known & set(crops[crops.source == "insight"].source_photo)
    formats = set()
    for file in crops.sample(300, random_state=0).file:
        image = Image.open(PROCESSED / "faces" / file)
        formats.add((image.size, image.mode, str(image.quantization)))
    assert len(formats) == 1
