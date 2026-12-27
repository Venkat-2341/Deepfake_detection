"""Train and evaluate logistic regression and random forest.

Run:  python -m src.training.train_classical
"""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid

from src.config import PROCESSED, REPORTS, ROOT, load_config
from src.data.crops import SET_NAMES, load_crops
from src.evaluation.metrics import evaluate, save_results
from src.features.handcrafted import GROUPS, extract_all, group_columns
from src.models.classical import BUILDERS

CACHE = PROCESSED / "handcrafted.npz"


def load_features(files):
    """Compute features once and reuse them while the file list is unchanged."""
    if CACHE.exists():
        saved = np.load(CACHE)
        if list(saved["files"]) == list(files):
            return saved["features"]
    features = extract_all(files)
    np.savez(CACHE, files=np.array(files, dtype=str), features=features)
    return features


def tune(name, grid, seed, train, val):
    """Fit every option on train and keep the one with the best validation AUC."""
    best, trials = None, []
    for options in ParameterGrid(grid):
        model = BUILDERS[name](seed, **options).fit(*train)
        auc = roc_auc_score(val[1], model.predict_proba(val[0])[:, 1])
        trials.append({"model": name, "options": str(options), "val_auc": round(auc, 4),
                       "train_auc": round(roc_auc_score(train[1], model.predict_proba(train[0])[:, 1]), 4)})
        if best is None or auc > best[0]:
            best = (auc, model, options)
    return best[1], best[2], trials


def main():
    config = load_config("classical")
    crops = pd.read_csv(PROCESSED / "crops.csv", dtype={"person": str})
    start = time.time()
    features = load_features(crops.file.tolist())
    assert np.isfinite(features).all() and features.shape[1] == sum(GROUPS.values())
    print(f"features {features.shape} in {time.time() - start:.0f}s", flush=True)
    sets = {n: load_crops(n, crops) for n in SET_NAMES}
    data = {n: (features[f.index], f.label.to_numpy()) for n, f in sets.items()}

    results, trials = [], []
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    for name in BUILDERS:
        start = time.time()
        model, options, log = tune(name, config[name], config["seed"], data["train"], data["val"])
        trials += log
        print(f"{name}: best {options} in {time.time() - start:.0f}s", flush=True)
        joblib.dump(model, ROOT / "checkpoints" / f"{name}.joblib")
        for set_name in SET_NAMES[1:]:
            results += evaluate(name, set_name, sets[set_name], model.predict_proba(data[set_name][0])[:, 1])
    save_results(results)
    pd.DataFrame(trials).to_csv(REPORTS / "tuning_classical.csv", index=False)

    ablation = []      # which feature group carries the signal?
    for group in GROUPS:
        columns = group_columns(group)
        model = BUILDERS["logistic_regression"](config["seed"], C=1.0).fit(data["train"][0][:, columns], data["train"][1])
        ablation.append({"features": group} | {n: round(roc_auc_score(data[n][1], model.predict_proba(
            data[n][0][:, columns])[:, 1]), 3) for n in SET_NAMES[1:]})
    pd.DataFrame(ablation).to_csv(REPORTS / "ablation_classical.csv", index=False)
    print(pd.DataFrame(trials).to_string(index=False), "\n")
    print(pd.DataFrame(ablation).to_string(index=False), "\n")
    print(pd.DataFrame(results).round(3).to_string(index=False), "\nDONE")


if __name__ == "__main__":
    main()
