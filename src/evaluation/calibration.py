"""Make the confidence honest: '70% fake' should be right about 70% of the time.

Temperature scaling divides the raw score by one number T, learned on validation
data. T > 1 means the model was overconfident. The ranking (AUC) cannot change.
Real and fake count equally, i.e. we assume an uploaded photo is 50/50 beforehand.
Run:  python -m src.evaluation.calibration
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.config import REPORTS, ROOT

MODELS = ["small_cnn", "efficientnet_b0", "resnet50", "clip_linear"]
TEST_SETS = ["test_seen", "test_unseen", "test_140k"]


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def class_weights(labels):
    """Weights that make real and fake count equally; they sum to 1."""
    return np.where(labels == 1, 0.5 / (labels == 1).sum(), 0.5 / (labels == 0).sum())


def fit_temperature(logits, labels):
    signed, weights = np.where(labels == 1, logits, -logits), class_weights(labels)

    def loss(log_t):       # weighted log-loss
        return (weights * np.logaddexp(0, -signed / np.exp(log_t))).sum()
    return float(np.exp(minimize_scalar(loss, bounds=(-3, 5), method="bounded").x))


def reliability(probability, labels, bins=10):
    """Per confidence bin: what the model said versus how often it was fake."""
    weights, index = class_weights(labels), np.minimum((probability * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        mask = index == b
        if mask.any():
            w = weights[mask] / weights[mask].sum()
            rows.append({"said": (w * probability[mask]).sum(), "actually_fake": (w * labels[mask]).sum(),
                         "share": weights[mask].sum(), "n": int(mask.sum())})
    return pd.DataFrame(rows)


def calibration_error(probability, labels):
    """Average gap between stated and true frequency (0 = perfectly honest)."""
    table = reliability(probability, labels)
    return float((table.share * (table.said - table.actually_fake).abs()).sum())


def main():
    rows, temperatures, curves = [], {}, []
    for name in MODELS:
        scores = pd.read_csv(ROOT / "checkpoints" / name / "predictions.csv")
        val = scores[scores.set == "val"]
        t = temperatures[name] = fit_temperature(val.logit.to_numpy(), val.label.to_numpy())
        for set_name in TEST_SETS:
            part = scores[scores.set == set_name]
            labels, logits = part.label.to_numpy(), part.logit.to_numpy()
            rows.append({"model": name, "temperature": t, "set": set_name,
                         "error_before": calibration_error(sigmoid(logits), labels),
                         "error_after": calibration_error(sigmoid(logits / t), labels)})
            curves.append(reliability(sigmoid(logits / t), labels).assign(model=name, set=set_name))
    pd.DataFrame(rows).round(4).to_csv(REPORTS / "calibration.csv", index=False)
    pd.concat(curves).round(4).to_csv(REPORTS / "reliability.csv", index=False)
    (ROOT / "checkpoints" / "temperatures.json").write_text(json.dumps(temperatures, indent=2))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
