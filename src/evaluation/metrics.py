"""One scoring function shared by all models, so results are comparable."""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from src.config import REPORTS


def auc_interval(labels, scores, rounds=200, seed=0):
    """95% bootstrap interval: how much the AUC could move by chance."""
    rng = np.random.default_rng(seed)
    real, fake = scores[labels == 0], scores[labels == 1]
    draws = [roc_auc_score(np.r_[np.zeros(len(real)), np.ones(len(fake))],
                           np.r_[rng.choice(real, len(real)), rng.choice(fake, len(fake))])
             for _ in range(rounds)]
    return np.percentile(draws, [2.5, 97.5])


def evaluate(model_name, set_name, frame, scores, threshold=0.5):
    """Score a set as a whole, then each generator against the real photos."""
    labels, scores = frame.label.to_numpy(), np.asarray(scores)
    fakes = sorted(frame.source[labels == 1].unique())
    views = {"all": np.ones(len(frame), bool)}
    if len(fakes) > 1:
        views |= {f: (labels == 0) | (frame.source == f).to_numpy() for f in fakes}
    rows = []
    for view, mask in views.items():
        y, s = labels[mask], scores[mask]
        low, high = auc_interval(y, s)
        guess = s >= threshold
        rows.append({"model": model_name, "set": set_name, "fakes": view, "n": len(y),
                     "auc": roc_auc_score(y, s), "auc_low": low, "auc_high": high,
                     "f1": f1_score(y, guess), "balanced_acc": balanced_accuracy_score(y, guess),
                     "real_called_fake": guess[y == 0].mean(), "fake_caught": guess[y == 1].mean()})
    return rows


def save_results(rows):
    """Add rows to reports/results.csv, replacing older rows of the same models."""
    path, new = REPORTS / "results.csv", pd.DataFrame(rows).round(4)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old.model.isin(new.model)], new])
    new.to_csv(path, index=False)
