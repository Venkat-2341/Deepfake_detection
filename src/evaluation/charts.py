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
plt.rcParams.update({"font.size": 10, "svg.hashsalt": "deepfake", "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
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


def save_svg(fig, name):
    """Vector version for the README; stays sharp at any size."""
    fig.savefig(REPORTS / "figures" / f"{name}.svg", bbox_inches="tight", facecolor="white", metadata={"Date": None})
    plt.close(fig)


def clean(axis):
    axis.set_axisbelow(True), axis.tick_params(length=0)
    for side in ("left", "bottom"):
        axis.spines[side].set_visible(False)


def headline():
    """README hero: seen versus unseen AUC, one row per model."""
    results = pd.read_csv(REPORTS / "results.csv").query("fakes == 'all'").set_index(["set", "model"]).auc
    tests = [("test_seen", "Seen generators (Stable Diffusion)", BLUE, "o", 9),
             ("test_unseen", "Unseen generator (InsightFace)", ORANGE, "s", 9),
             ("test_140k", "Unseen dataset (StyleGAN, 140k)", AQUA, "^", -16)]
    fig, axis = plt.subplots(figsize=(9.4, 4.7))
    for y, model in enumerate(NAMES):
        values = [results[(t[0], model)] for t in tests]
        axis.plot([min(values), max(values)], [y, y], color=GRID, lw=5, solid_capstyle="round", zorder=1)
        for value, (_, _, color, marker, offset) in zip(values, tests):
            axis.plot(value, y, marker, ms=11, color=color, mec="white", mew=1.6, zorder=3)
            axis.annotate(f"{value:.2f}" if value < 0.995 else ">0.99", (value, y), xytext=(0, offset),
                          textcoords="offset points", ha="center", fontsize=9.5, zorder=4)
    axis.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
    axis.text(0.505, -0.72, "guessing", fontsize=9, color=MUTED)
    axis.set(xlim=(0.25, 1.05), ylim=(len(NAMES) - 0.45, -0.85), xlabel="AUC (1.0 = perfect)")
    axis.set_yticks(range(len(NAMES)), NAMES.values(), fontsize=11)
    axis.grid(axis="x", color=GRID, lw=0.8)
    clean(axis)
    for _, label, color, marker, _ in tests:
        axis.plot([], [], marker, ms=10, color=color, mec="white", label=label)
    axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.42, -0.13), fontsize=9.5, handletextpad=0.2)
    fig.suptitle("The CNNs fail on a generator they never saw. CLIP does not.", x=0.0, ha="left", fontsize=14,
                 fontweight="bold", y=0.96)
    save_svg(fig, "headline")


def leak():
    """What a model scored from one file property alone, before and after the fix."""
    before = pd.read_csv(REPORTS / "format_trap.csv").set_index("features").seen_auc
    after = pd.read_csv(REPORTS / "format_trap_after.csv").set_index("clue").test_seen
    same = after["width, height, JPEG table"]
    rows = [("Image size", before["image size only"], same), ("JPEG table", before["JPEG table only"], same),
            ("Compressed file size", before["bytes per pixel only"], after["file size (partly content)"])]
    fig, axis = plt.subplots(figsize=(8.6, 2.5))
    for y, (_, old, new) in enumerate(rows):
        axis.annotate("", (new + 0.012, y), (old - 0.012, y), arrowprops={"arrowstyle": "-|>", "color": GRAY, "lw": 1.6})
        for value, color, marker in ((old, ORANGE, "s"), (new, BLUE, "o")):
            axis.plot(value, y, marker, ms=11, color=color, mec="white", mew=1.6, zorder=3)
            axis.annotate(f"{value:.2f}", (value, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5)
    axis.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
    axis.set(xlim=(0.44, 1.04), ylim=(2.5, -0.75), xlabel="AUC without looking at a single pixel (0.5 = guessing)")
    axis.set_yticks(range(3), [r[0] for r in rows], fontsize=11)
    axis.grid(axis="x", color=GRID, lw=0.8)
    clean(axis)
    axis.plot([], [], "s", ms=10, color=ORANGE, label="Raw dataset"), axis.plot([], [], "o", ms=10, color=BLUE, label="After the fix")
    axis.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=9.5, handletextpad=0.2)
    save_svg(fig, "leak")


def face_size():
    """CLIP's main weakness: small faces."""
    data = pd.read_csv(REPORTS / "clip_errors_by_face_size.csv", index_col=0).loc["insight"]
    fig, axis = plt.subplots(figsize=(7.2, 2.9))
    axis.bar(range(len(data)), data * 100, width=0.62, color=BLUE)
    for x, value in enumerate(data):
        axis.text(x, value * 100 + 2, f"{value:.0%}", ha="center", fontsize=10.5)
    labels = ["80 or less", "81-120", "121-180", "181-240", "over 240"]
    axis.set_xticks(range(len(data)), labels)
    axis.set(ylim=(0, 112), xlabel="Face crop size in the original photo (pixels)")
    axis.set_yticks([]), clean(axis)
    axis.axhline(0, color=GRAY, lw=1)
    axis.set_title("InsightFace fakes caught by CLIP", loc="left", fontsize=11.5)
    save_svg(fig, "face_size")


if __name__ == "__main__":
    comparison(), robustness(), calibration(), headline(), leak(), face_size()
