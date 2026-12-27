"""Draw the final comparison figures from the saved result tables.

Run:  python -m src.evaluation.charts
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.config import REPORTS

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
NAMES = {"logistic_regression": "Logistic regression", "random_forest": "Random forest",
         "small_cnn": "Small CNN", "efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50",
         "clip_linear": "CLIP + linear"}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130})


def save(fig, name):
    fig.savefig(REPORTS / "figures" / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def comparison():
    """One panel per test, one dot per model."""
    results = pd.read_csv(REPORTS / "results.csv").query("fakes == 'all'").set_index(["set", "model"])
    panels = [("test_seen", "Seen generators"), ("test_unseen", "Unseen: InsightFace"),
              ("test_140k", "Unseen: StyleGAN (140k)")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    for axis, (set_name, title) in zip(axes, panels):
        for y, model in enumerate(NAMES):
            row = results.loc[(set_name, model)]
            color = BLUE if model == "clip_linear" else GRAY
            axis.plot([row.auc_low, row.auc_high], [y, y], color=color, lw=2, solid_capstyle="round")
            axis.plot(row.auc, y, "o", ms=9, color=color, mec="white", mew=1.5)
            axis.annotate(f"{row.auc:.3f}", (row.auc, y), xytext=(0, 8), textcoords="offset points",
                          ha="center", fontsize=8.5, color=INK,
                          bbox={"fc": "white", "ec": "none", "pad": 0.8})
        axis.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)))
        axis.set(xlim=(0.22, 1.08), ylim=(len(NAMES) - 0.5, -0.7), title=title, xlabel="AUC")
        axis.title.set_fontsize(10.5)
        axis.grid(axis="x", color=GRID, lw=0.8), axis.set_axisbelow(True)
        axis.tick_params(length=0)
        axis.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(NAMES)), NAMES.values())
    axes[0].text(0.49, 5.35, "guessing", ha="right", fontsize=8, color=MUTED)
    fig.suptitle("Only CLIP carries over to a generator it never trained on", x=0.01, ha="left", fontsize=12.5, y=1.05)
    save(fig, "comparison")


def robustness():
    """Heatmaps: darker = higher AUC."""
    data = pd.concat(pd.read_csv(REPORTS / f"robustness_{m}.csv") for m in NAMES)
    cmap = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#257de0", "#0d3f7a"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.3), sharey=True)
    for axis, (group, title) in zip(axes, [("seen", "Seen generators"), ("unseen", "Unseen: InsightFace")]):
        table = data[data.fakes == group].pivot(index="model", columns="condition", values="auc")
        table = table.loc[list(NAMES), data.condition.unique()]
        axis.imshow(table, cmap=cmap, vmin=0.4, vmax=1.0, aspect="auto")
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                value = table.iloc[i, j]
                axis.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9,
                          color="white" if value > 0.64 else INK)
        axis.set_xticks(range(table.shape[1]), table.columns, rotation=30, ha="right")
        axis.set_yticks(range(len(NAMES)), NAMES.values())
        axis.set_xticks([x - 0.5 for x in range(1, table.shape[1])], minor=True)
        axis.set_yticks([y - 0.5 for y in range(1, len(NAMES))], minor=True)
        axis.grid(which="minor", color="white", lw=2)
        axis.tick_params(which="both", length=0)
        axis.set_title(title, fontsize=10.5)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.suptitle("AUC after damaging the same 3,000 test faces (0.5 = guessing)", x=0.01, ha="left", fontsize=12.5, y=1.03)
    fig.tight_layout()
    save(fig, "robustness")


def calibration():
    """Said versus actual, for CLIP."""
    data = pd.read_csv(REPORTS / "reliability.csv").query("model == 'clip_linear'")
    lines = [("test_seen", "Seen generators", BLUE, "o"), ("test_unseen", "Unseen: InsightFace", ORANGE, "s"),
             ("test_140k", "Unseen: StyleGAN (140k)", AQUA, "^")]
    fig, axis = plt.subplots(figsize=(5.4, 4.6))
    axis.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (3, 3)), label="Perfectly honest")
    for set_name, label, color, marker in lines:
        part = data[data.set == set_name]
        axis.plot(part.said, part.actually_fake, color=color, lw=2, marker=marker, ms=8, mec="white", mew=1.5, label=label)
    axis.set(xlabel="What CLIP says: probability of fake", ylabel="How often it really was fake", xlim=(0, 1), ylim=(0, 1.02))
    axis.grid(color=GRID, lw=0.8), axis.set_axisbelow(True), axis.tick_params(length=0)
    axis.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    axis.set_title("CLIP's percentages are honest only on familiar data", loc="left", fontsize=11.5)
    save(fig, "calibration")


if __name__ == "__main__":
    comparison(), robustness(), calibration()
