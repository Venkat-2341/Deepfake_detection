"""Compare each InsightFace fake with the very photo it was made from.

Both show the same scene, so background, clothes, lighting or photo choice cannot
explain a difference. 0.5 = the model cannot tell which of the two is fake.
Run:  python -m src.evaluation.paired_check
"""
import pandas as pd

from src.config import PROCESSED, REPORTS, ROOT

MODELS = ["small_cnn", "efficientnet_b0", "resnet50", "clip_linear"]


def main():
    crops = pd.read_csv(PROCESSED / "crops.csv", dtype={"person": str})
    file_of = crops.set_index("path").file
    fakes = crops[crops.source == "insight"]
    pairs = pd.DataFrame({"fake": fakes.file.values, "real": file_of.reindex(fakes.source_photo).values}).dropna()
    rows = []
    for name in MODELS:
        scores = pd.read_csv(ROOT / "checkpoints" / name / "predictions.csv")
        scores = scores[scores.set == "test_unseen"].set_index("file").logit
        fake, real = scores.loc[pairs.fake].values, scores.loc[pairs.real].values
        rows.append({"model": name, "pairs": len(pairs), "fake_scored_higher": (fake > real).mean(),
                     "fakes_caught": (fake > 0).mean(), "originals_flagged": (real > 0).mean()})
    result = pd.DataFrame(rows).round(3)
    result.to_csv(REPORTS / "paired_check.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
