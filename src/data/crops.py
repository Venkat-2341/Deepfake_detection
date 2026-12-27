"""Load the finished face crops for one experiment set. Models use only this."""
import pandas as pd

from src.config import PROCESSED

SET_NAMES = ["train", "val", "test_seen", "test_unseen", "test_unseen_strict", "test_140k"]
SEEN = ["wiki", "text2img", "inpainting"]


def load_crops(name, crops=None):
    if crops is None:
        crops = pd.read_csv(PROCESSED / "crops.csv", dtype={"person": str})
    if name in ("train", "val"):
        return crops[crops.source.isin(SEEN) & (crops.split == name)]
    test = crops.split == "test"
    if name == "test_seen":
        return crops[crops.source.isin(SEEN) & test]
    # crops.csv only holds InsightFace fakes whose true source photo is in test;
    # their own "split" column follows the (misleading) file name.
    real, fake = (crops.source == "wiki") & test, crops.source == "insight"
    if name == "test_unseen":
        return crops[real | fake]
    if name == "test_unseen_strict":
        return crops[real | (fake & test)]
    if name == "test_140k":
        return crops[crops.source.isin(["ffhq", "stylegan"])]
    raise ValueError(f"unknown set {name!r}, expected one of {SET_NAMES}")
