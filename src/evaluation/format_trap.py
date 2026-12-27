"""Show that raw DFF can be 'solved' without looking at a single face.

The classifier only receives file facts (size, JPEG table, bytes per pixel).
Run:  python -m src.evaluation.format_trap
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from src.config import PROCESSED, REPORTS

FEATURE_SETS = {
    "image size only": ["width", "height"],
    "JPEG table only": ["jpeg_table_sum"],
    "bytes per pixel only": ["bytes_per_pixel"],
    "all file facts": ["width", "height", "jpeg_table_sum", "bytes_per_pixel"],
}


def main():
    index = pd.read_csv(PROCESSED / "index.csv", dtype={"person": str})
    index = index[index.readable].copy()
    index["bytes_per_pixel"] = index.file_bytes / (index.width * index.height)
    train = index[(index.split == "train") & (index.role == "seen")]
    test = index[index.split == "test"]
    tests = {"seen": test[test.role == "seen"],
             "unseen": test[(test.source == "wiki") | (test.role == "unseen")]}
    rows = []
    for name, columns in FEATURE_SETS.items():
        model = RandomForestClassifier(100, min_samples_leaf=5, class_weight="balanced",
                                       random_state=42, n_jobs=16)
        model.fit(train[columns], train.label)
        row = {"features": name}
        for test_name, frame in tests.items():
            score = model.predict_proba(frame[columns])[:, 1]
            row[f"{test_name}_auc"] = roc_auc_score(frame.label, score)
            row[f"{test_name}_acc"] = accuracy_score(frame.label, score > 0.5)
        rows.append(row)
    result = pd.DataFrame(rows).round(4)
    result.to_csv(REPORTS / "format_trap.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
