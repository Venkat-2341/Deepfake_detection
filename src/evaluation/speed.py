"""Time and size of each model for one photo at a time, as on the website.

Run when the GPU is idle:  python -m src.evaluation.speed
"""
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import PROCESSED, REPORTS, ROOT
from src.data.crops import load_crops
from src.models.predictors import ALL_MODELS, CLASSICAL, load_predictor


def milliseconds(predictor, images):
    for image in images[:3]:
        predictor([image])                        # warm-up, not timed
    times = []
    for image in images:
        start = time.perf_counter()
        predictor([image])                        # returns numpy, so the GPU has finished
        times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000)


def size_mb(name):
    if name in CLASSICAL:
        return (ROOT / "checkpoints" / f"{name}.joblib").stat().st_size / 1e6
    model = load_predictor(name, "cpu")
    network = model.encoder if name == "clip_linear" else model.model
    return sum(p.numel() * 4 for p in network.parameters()) / 1e6      # 4 bytes per weight


def main():
    torch.set_num_threads(8)
    files = load_crops("test_seen").file.sample(20, random_state=0)
    images = [Image.open(PROCESSED / "faces" / f).convert("RGB") for f in files]
    rows = []
    for name in ALL_MODELS:
        row = {"model": name, "size_mb": size_mb(name), "cpu_ms": milliseconds(load_predictor(name, "cpu"), images)}
        row["gpu_ms"] = np.nan if name in CLASSICAL else milliseconds(load_predictor(name, "cuda"), images)
        rows.append(row)
    result = pd.DataFrame(rows).round(2)
    result.to_csv(REPORTS / "speed.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
