"""How much does each model suffer when photos are compressed, blurred or shrunk?

Every condition uses the same 3,000 test faces: 1,000 real, 1,000 from seen
generators, 1,000 from the unseen one.
Run:  python -m src.evaluation.robustness model [model ...]
"""
import argparse
import io
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score

from src.config import PROCESSED, REPORTS
from src.data.crops import load_crops
from src.features.handcrafted import describe_images
from src.models.predictors import ALL_MODELS, CLASSICAL, load_predictor


def jpeg(quality):
    def apply(image):
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=quality)
        return Image.open(buffer).convert("RGB")
    return apply


def blur(sigma):
    return lambda image: image.filter(ImageFilter.GaussianBlur(sigma))


def shrink(side):
    return lambda image: image.resize((side, side), Image.BILINEAR).resize(image.size, Image.BILINEAR)


CONDITIONS = {"original": lambda image: image, "JPEG 70": jpeg(70), "JPEG 50": jpeg(50), "JPEG 30": jpeg(30),
              "blur 1px": blur(1), "blur 2px": blur(2), "shrink 112": shrink(112), "shrink 56": shrink(56)}


def sample_faces(per_group=1000, seed=0):
    test = load_crops("test_unseen")
    seen = load_crops("test_seen")
    groups = {"real": test[test.label == 0], "seen": seen[seen.label == 1], "unseen": test[test.label == 1]}
    return pd.concat([frame.sample(per_group, random_state=seed).assign(group=name) for name, frame in groups.items()])


def load_batch(files, condition):
    images = []
    for file in files:
        with Image.open(PROCESSED / "faces" / file) as image:
            images.append(CONDITIONS[condition](image.convert("RGB")))
    return images


def describe_batch(files, condition):
    return describe_images(load_batch(files, condition))


def score_condition(models, files, condition, pool, size=100):
    """Return {model name: scores}. Classical models share one feature pass."""
    chunks = [files[i:i + size] for i in range(0, len(files), size)]
    scores = {}
    classical = [name for name in models if name in CLASSICAL]
    if classical:
        features = np.concatenate(list(pool.map(describe_batch, chunks, [condition] * len(chunks))))
        scores |= {name: models[name].model.predict_proba(features)[:, 1] for name in classical}
    networks = {name: [] for name in models if name not in CLASSICAL}
    if networks:
        for images in pool.map(load_batch, chunks, [condition] * len(chunks)):
            for name in networks:
                networks[name].append(models[name](images))
    return scores | {name: np.concatenate(parts) for name, parts in networks.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=ALL_MODELS)
    names = parser.parse_args().models
    faces, rows = sample_faces(), []
    with ProcessPoolExecutor(12) as pool:
        list(pool.map(abs, range(12)))            # start workers before the GPU is used
        models = {name: load_predictor(name) for name in names}
        for condition in CONDITIONS:
            start = time.time()
            for name, score in score_condition(models, faces.file.tolist(), condition, pool).items():
                for group in ("seen", "unseen"):
                    mask = faces.group.isin(["real", group]).to_numpy()
                    rows.append({"model": name, "condition": condition, "fakes": group,
                                 "auc": roc_auc_score(faces.label[mask], score[mask]),
                                 "fake_caught": (score[(faces.group == group).to_numpy()] > 0.5).mean(),
                                 "real_called_fake": (score[(faces.group == "real").to_numpy()] > 0.5).mean()})
            print(f"{condition}: {time.time() - start:.0f}s", flush=True)
    for name in names:
        pd.DataFrame([r for r in rows if r["model"] == name]).round(4).to_csv(
            REPORTS / f"robustness_{name}.csv", index=False)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
