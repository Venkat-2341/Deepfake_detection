"""Find which real photo each edited fake was made from.

InsightFace files are not made from the real photo that shares their name, so we
compare tiny grayscale thumbnails of every fake with every real photo (on GPU).
Inpainting, where the name is right, tells us how reliable the matching is.

Run:  python -m src.data.match_sources
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import DFF_IMAGES, PROCESSED

SIZE = 24


def thumbnail(path):
    """Squash to SIZE x SIZE, as the generators did, and standardise."""
    with Image.open(DFF_IMAGES / path) as image:
        pixels = np.asarray(image.convert("L").resize((SIZE, SIZE), Image.BOX), np.float32).ravel()
    pixels = pixels - pixels.mean()
    return pixels / (np.linalg.norm(pixels) + 1e-6)


def load(paths, device):
    with ProcessPoolExecutor(max_workers=16) as pool:
        return torch.from_numpy(np.stack(list(pool.map(thumbnail, paths, chunksize=200)))).to(device)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    index = pd.read_csv(PROCESSED / "index.csv", dtype={"person": str})
    real = index[index.source == "wiki"].reset_index(drop=True)
    real_vectors = load(real.path, device)
    results = []
    for source in ["inpainting", "insight"]:
        fake = index[index.source == source].reset_index(drop=True)
        best = [(chunk @ real_vectors.T).topk(2, dim=1) for chunk in load(fake.path, device).split(2000)]
        similarity = torch.cat([b.values for b in best]).cpu().numpy()
        position = torch.cat([b.indices for b in best]).cpu().numpy()
        results.append(pd.DataFrame({
            "path": fake.path, "source": source, "own_person": fake.person, "own_split": fake.split,
            "match_path": real.path.values[position[:, 0]],
            "match_person": real.person.values[position[:, 0]],
            "match_split": real.split.values[position[:, 0]],
            "similarity": similarity[:, 0], "margin": similarity[:, 0] - similarity[:, 1]}))
    matches = pd.concat(results)
    matches.to_csv(PROCESSED / "source_matches.csv", index=False)
    for source, group in matches.groupby("source"):
        print(f"\n{source}: same name = {(group.own_person == group.match_person).mean():.4f}")
        print(group.similarity.describe(percentiles=[.01, .05, .25, .5]).round(3).to_string())
        sure = group[(group.similarity > 0.95) & (group.margin > 0.02)]
        print("confident:", len(sure), "| confident & name matches:", round((sure.own_person == sure.match_person).mean(), 4))
        test = sure[sure.own_split == "test"]
        print("confident test fakes by split of true source:", test.match_split.value_counts().to_dict())


if __name__ == "__main__":
    main()
