"""Pictures of CLIP's most confident mistakes.

Run:  python -m src.evaluation.error_grid
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from src.config import PROCESSED, REPORTS, ROOT

ROWS = [("test_unseen", "wiki", "real (DFF)\ncalled fake"), ("test_140k", "ffhq", "real (FFHQ)\ncalled fake"),
        ("test_seen", "inpainting", "inpainting\nmissed"), ("test_unseen", "insight", "InsightFace\nmissed"),
        ("test_140k", "stylegan", "StyleGAN\nmissed")]


def main(columns=8):
    scores = pd.read_csv(ROOT / "checkpoints" / "clip_linear" / "predictions.csv")
    fig, axes = plt.subplots(len(ROWS), columns, figsize=(columns * 1.4, len(ROWS) * 1.5))
    for axis_row, (set_name, source, title) in zip(axes, ROWS):
        part = scores[(scores.set == set_name) & (scores.source == source)]
        worst = part.sort_values("logit", ascending=part.label.iloc[0] == 1).head(columns)
        for axis, file in zip(axis_row, worst.file):
            axis.imshow(Image.open(PROCESSED / "faces" / file))
            axis.set_xticks([]), axis.set_yticks([])
        axis_row[0].set_ylabel(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "clip_errors.png", dpi=90)


if __name__ == "__main__":
    main()
