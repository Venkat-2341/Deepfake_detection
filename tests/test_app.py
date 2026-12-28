import csv

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from app.detector import FAKE, REAL, UNSURE, Detector, Result, decide
from app.feedback import save_feedback
from app.heatmap import overlay
from src.config import PROCESSED, ROOT
from src.data.image_table import resolve
from src.models.predictors import load_predictor, to_batch
from src.training.retrain_feedback import is_acceptable, reviewed_faces

BAND = [0.3, 0.7]


@pytest.mark.parametrize("p, verdict, confidence", [(0.7, FAKE, 0.7), (0.95, FAKE, 0.95), (0.1, REAL, 0.9), (0.5, UNSURE, 0.5)])
def test_verdict_and_confidence(p, verdict, confidence):
    assert decide(p, BAND) == (verdict, pytest.approx(confidence))


def test_photo_is_saved_only_with_consent(tmp_path):
    result = Result(FAKE, 0.8, 0.8, Image.new("RGB", (224, 224)))
    assert save_feedback(result, "Fake", False, tmp_path) is False
    assert not (tmp_path / "faces").exists()
    assert save_feedback(result, "Real", True, tmp_path) is True
    assert len(list((tmp_path / "faces").iterdir())) == 1
    rows = list(csv.DictReader(open(tmp_path / "queue.csv")))
    assert [r["answer"] for r in rows] == ["Fake", "Real"] and all(r["reviewed_label"] == "" for r in rows)


def test_unreviewed_feedback_is_never_used(tmp_path):
    save_feedback(Result(FAKE, 0.8, 0.8, Image.new("RGB", (224, 224))), "Fake", True, tmp_path)
    assert len(reviewed_faces(tmp_path)[0]) == 0


def test_worse_model_is_rejected():
    old = {"val": 0.99, "test_unseen": 0.95}
    assert is_acceptable(old, {"val": 0.989, "test_unseen": 0.96})
    assert not is_acceptable(old, {"val": 0.999, "test_unseen": 0.90})


def test_overlay_colours_only_influential_areas():
    crop, influence = Image.new("RGB", (224, 224), (128, 128, 128)), np.zeros((8, 8))
    influence[0, 0] = 5
    picture = np.asarray(overlay(crop, influence)).astype(int)
    assert picture[5, 5, 0] > picture[5, 5, 2] + 50           # orange where it matters
    assert np.abs(picture[200, 200] - 128).max() <= 2         # untouched elsewhere


@pytest.mark.skipif(not (ROOT / "checkpoints/clip_linear/head.joblib").exists(), reason="train CLIP first")
def test_area_influence_matches_the_normal_score():
    """The hand-written forward pass must equal CLIP's own one when nothing is left out."""
    predictor = load_predictor("clip_linear")
    face = Image.fromarray(np.random.default_rng(0).integers(0, 255, (224, 224, 3), np.uint8))
    with torch.inference_mode():
        batch = to_batch([face], predictor.device)
        same = torch.cosine_similarity(predictor.encoder(batch), predictor.encoder.without_areas(batch, 8)[:1])
    assert same.item() > 0.9999
    assert predictor.area_influence(face, 8).shape == (8, 8)


@pytest.mark.skipif(not (PROCESSED / "crops.csv").exists(), reason="needs the processed dataset")
def test_website_scores_match_the_tested_ones():
    """The site must process a photo exactly like the evaluation did."""
    crops = pd.read_csv(PROCESSED / "crops.csv", low_memory=False)
    crops = crops[crops.source.isin(["ffhq", "stylegan"])].sample(12, random_state=0)
    detector = Detector()
    for row in crops.itertuples():
        site = detector.analyse(Image.open(resolve(row.path))).fake_probability
        stored = detector.fake_probability([Image.open(PROCESSED / "faces" / row.file).convert("RGB")])[0]
        assert site == pytest.approx(stored, abs=0.05)
