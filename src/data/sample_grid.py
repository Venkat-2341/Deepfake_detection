"""Save a grid of the same people across all four DFF sources.

Run:  python -m src.data.sample_grid
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from src.config import DFF_IMAGES, PROCESSED, REPORTS

SOURCES = ["wiki", "text2img", "inpainting", "insight"]


def main(n_people=6):
    index = pd.read_csv(PROCESSED / "index.csv", dtype={"person": str})
    picks = index[(index.source == "wiki") & (index.split == "train")].sample(n_people, random_state=1)
    fig, axes = plt.subplots(len(SOURCES), n_people, figsize=(2 * n_people, 8.6))
    for column, path in enumerate(picks.path):
        for row, source in enumerate(SOURCES):
            axis = axes[row, column]
            axis.imshow(Image.open(DFF_IMAGES / path.replace("wiki/", f"{source}/")).convert("RGB"))
            axis.set_xticks([]), axis.set_yticks([])
            if column == 0:
                axis.set_ylabel("real (wiki)" if source == "wiki" else source)
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "dff_samples.png", dpi=80)


if __name__ == "__main__":
    main()
