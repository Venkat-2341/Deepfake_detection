"""Add REVIEWED feedback to CLIP's training data and refit its last layer.

1. Open data/feedback/queue.csv, look at each saved face, and set reviewed_label to
   0 (real) or 1 (fake). Leave it empty when you cannot verify it: visitors guess too.
2. Run:  python -m src.training.retrain_feedback
The new model replaces the old one only if it is no worse on the fixed checks.
"""
import datetime
import shutil

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from src.config import PROCESSED, REPORTS, ROOT, load_config
from src.data.crops import load_crops
from src.evaluation.calibration import fit_temperature
from src.models.classical import logistic_regression
from src.models.predictors import ClipPredictor, to_batch

FEEDBACK, MODEL = ROOT / "data" / "feedback", ROOT / "checkpoints" / "clip_linear"
MINIMUM = 20           # reviewed faces needed of each kind
REPEAT = 5             # each reviewed face counts as much as this many training faces
TOLERANCE = 0.002      # AUC drop accepted as noise


def reviewed_faces(folder=FEEDBACK):
    queue = pd.read_csv(folder / "queue.csv")
    queue = queue[queue.photo_saved & queue.reviewed_label.isin([0, 1])]
    return [folder / "faces" / f"{i}.png" for i in queue.id], queue.reviewed_label.astype(int).to_numpy()


def saved_features(name):
    return np.load(PROCESSED / "clip_features" / f"{name}.npz")["features"]


def is_acceptable(old, new):
    """No check may get worse by more than the tolerance."""
    return all(new[name] >= old[name] - TOLERANCE for name in old)


def main():
    if not (FEEDBACK / "queue.csv").exists():
        raise SystemExit("No feedback yet.")
    files, labels = reviewed_faces()
    if min((labels == 0).sum(), (labels == 1).sum()) < MINIMUM:
        raise SystemExit(f"Need {MINIMUM} reviewed faces of each kind, have {(labels == 0).sum()} real "
                         f"and {(labels == 1).sum()} fake.")
    config, predictor = load_config("clip_linear"), ClipPredictor("clip_linear", "cuda")
    with torch.inference_mode():
        extra = np.concatenate([predictor.encoder(to_batch([Image.open(f).convert("RGB")], "cuda")).cpu().numpy()
                                for f in files])
    train = load_crops("train")
    copies = ["train", *[f"train_augmented{i}" for i in range(config["augmented_copies"])]]
    x = np.concatenate([saved_features(c) for c in copies] + [extra] * REPEAT)
    y = np.concatenate([np.tile(train.label.to_numpy(), len(copies)), np.tile(labels, REPEAT)])
    trials = pd.read_csv(REPORTS / "tuning_clip_linear.csv")
    new_head = logistic_regression(config["seed"], trials.C[trials.val_auc.idxmax()]).fit(x, y)

    checks = {name: (saved_features(name), load_crops(name).label.to_numpy()) for name in ("val", "test_unseen", "test_140k")}
    old, new = ({n: roc_auc_score(t, head.decision_function(f)) for n, (f, t) in checks.items()}
                for head in (predictor.head, new_head))
    print(pd.DataFrame({"old": old, "new": new}).round(4).to_string())
    if not is_acceptable(old, new):
        raise SystemExit("The new model is worse on at least one check. Keeping the old one.")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy(MODEL / "head.joblib", MODEL / f"head_before_{stamp}.joblib")
    joblib.dump(new_head, MODEL / "head.joblib")
    print(f"Replaced; backup: head_before_{stamp}.joblib. Restart the website to use it.")
    print(f"Temperature on validation data: {fit_temperature(new_head.decision_function(checks['val'][0]), checks['val'][1]):.3f} "
          "(update checkpoints/temperatures.json if far from the current value)")


if __name__ == "__main__":
    main()
