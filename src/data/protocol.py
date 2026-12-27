"""The single place that decides which images belong to which experiment.

train, val, test_seen : real + text2img + inpainting, split by person
test_unseen           : real test photos + InsightFace fakes whose TRUE source
                        photo is in the test split (file names are misleading)
test_unseen_strict    : same, and the person in the file name is in test too
"""
import pandas as pd

from src.config import PROCESSED

MIN_SIMILARITY = 0.95   # thumbnail correlation needed to trust a source match
MIN_MARGIN = 0.02       # lead over the second-best candidate
SET_NAMES = ["train", "val", "test_seen", "test_unseen", "test_unseen_strict"]


def load_index():
    index = pd.read_csv(PROCESSED / "index.csv", dtype={"person": str})
    matches = pd.read_csv(PROCESSED / "source_matches.csv", dtype={"match_person": str})
    matches = matches[(matches.source == "insight")
                      & (matches.similarity > MIN_SIMILARITY)
                      & (matches.margin > MIN_MARGIN)]
    # Left join: only confidently matched InsightFace rows get a match_split.
    return index.merge(matches[["path", "match_path", "match_person", "match_split"]],
                       on="path", how="left")


def select(name, index=None):
    """Return the rows of one experiment set."""
    index = load_index() if index is None else index
    seen = index.role == "seen"
    if name in ("train", "val"):
        return index[seen & (index.split == name)]
    test = index.split == "test"
    if name == "test_seen":
        return index[seen & test]
    real = (index.source == "wiki") & test
    fake = (index.source == "insight") & (index.match_split == "test")
    if name == "test_unseen":
        return index[real | fake]
    if name == "test_unseen_strict":
        return index[real | (fake & test)]
    raise ValueError(f"unknown set {name!r}, expected one of {SET_NAMES}")


if __name__ == "__main__":
    full = load_index()
    for set_name in SET_NAMES:
        print(f"{set_name:20s}", select(set_name, full).source.value_counts().to_dict())
