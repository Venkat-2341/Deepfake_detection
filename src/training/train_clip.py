"""Model 6, part 2: describe every face with CLIP, then train a linear layer.

Run:  python -m src.training.train_clip
"""
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.config import PROCESSED, REPORTS, ROOT, load_config
from src.data.crops import SET_NAMES, load_crops
from src.data.face_dataset import FaceDataset
from src.evaluation.metrics import evaluate, save_results
from src.models.classical import logistic_regression
from src.models.clip_encoder import ClipEncoder
from src.training.train_deep import seed_everything

CACHE = PROCESSED / "clip_features"


@torch.inference_mode()
def encode(encoder, frame, config, augment):
    loader = DataLoader(FaceDataset(frame, augment), batch_size=config["batch_size"],
                        num_workers=config["workers"], pin_memory=True)
    parts = []
    for images, _ in loader:
        with torch.autocast("cuda", torch.float16):
            parts.append(encoder(images.to("cuda", non_blocking=True)).float().cpu())
    return torch.cat(parts).numpy()


def cached_features(encoder, name, frame, config, augment=False):
    """Encode once; reuse while the file list and the encoder stay the same."""
    path = CACHE / f"{name}.npz"
    key = [config["encoder"], config["weights"], *frame.file]
    if path.exists():
        saved = np.load(path)
        if list(saved["key"]) == key:
            return saved["features"]
    start = time.time()
    features = encode(encoder, frame, config, augment)
    assert np.isfinite(features).all()
    CACHE.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("tmp_" + path.name)
    np.savez(temporary, key=np.array(key, dtype=str), features=features)
    temporary.rename(path)
    print(f"{name}: {len(frame)} faces in {time.time() - start:.0f}s", flush=True)
    return features


def main():
    config = load_config("clip_linear")
    seed_everything(config["seed"])
    encoder = ClipEncoder(config["encoder"], config["weights"]).to("cuda")
    train, val = load_crops("train"), load_crops("val")
    views = [cached_features(encoder, "train", train, config)]
    for copy in range(config["augmented_copies"]):
        views.append(cached_features(encoder, f"train_augmented{copy}", train, config, augment=True))
    x_train, y_train = np.concatenate(views), np.tile(train.label.to_numpy(), len(views))
    x_val = cached_features(encoder, "val", val, config)

    trials, best = [], None
    for C in config["C"]:
        start = time.time()
        model = logistic_regression(config["seed"], C).fit(x_train, y_train)
        auc = roc_auc_score(val.label, model.decision_function(x_val))
        trials.append({"C": C, "val_auc": auc, "train_auc": roc_auc_score(y_train, model.decision_function(x_train))})
        print(trials[-1], f"{time.time() - start:.0f}s", flush=True)
        if best is None or auc > best[0]:
            best = (auc, model, C)
    pd.DataFrame(trials).to_csv(REPORTS / "tuning_clip_linear.csv", index=False)
    model, folder = best[1], ROOT / "checkpoints" / "clip_linear"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "head.joblib")
    print("chosen C:", best[2], flush=True)

    rows, predictions = [], []
    for name in SET_NAMES[1:]:
        frame = load_crops(name)
        logits = model.decision_function(cached_features(encoder, name, frame, config))
        rows += evaluate("clip_linear", name, frame, 1 / (1 + np.exp(-logits)))
        predictions.append(frame[["file", "source", "label"]].assign(set=name, logit=logits))
    save_results(rows)
    pd.concat(predictions).to_csv(folder / "predictions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False), "\nDONE", flush=True)


if __name__ == "__main__":
    main()
