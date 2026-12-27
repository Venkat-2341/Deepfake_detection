"""Repeat the trap test on the processed crops, one suspicious clue at a time.

AUC near 0.5 = the clue no longer reveals the label. File size also depends on
what is in the picture (smooth skin compresses well), so it need not reach 0.5.
Run:  python -m src.evaluation.format_trap_after
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from src.config import PROCESSED, REPORTS
from src.data.crops import load_crops

CLUES = {"width, height, JPEG table": ["width", "height", "jpeg_table_sum"],
         "face resolution before resizing": ["work_side"],
         "colourfulness": ["colour"],
         "file size (partly content)": ["file_bytes"]}


def file_facts(file):
    path = PROCESSED / "faces" / file
    with Image.open(path) as image:
        return image.width, image.height, sum(image.quantization[0]), path.stat().st_size


def with_facts(frame):
    with ThreadPoolExecutor(16) as pool:
        facts = list(pool.map(file_facts, frame.file))
    columns = ["width", "height", "jpeg_table_sum", "file_bytes"]
    frame = pd.concat([frame.reset_index(drop=True), pd.DataFrame(facts, columns=columns)], axis=1)
    frame["work_side"] = np.minimum(frame.work_side, 224)   # larger faces are shrunk to 224
    return frame


def main():
    train = with_facts(load_crops("train"))
    tests = {name: with_facts(load_crops(name)) for name in ("test_seen", "test_unseen", "test_140k")}
    rows = []
    for clue, columns in CLUES.items():
        model = RandomForestClassifier(100, min_samples_leaf=100, class_weight="balanced",
                                       random_state=42, n_jobs=16).fit(train[columns], train.label)
        rows.append({"clue": clue} | {name: roc_auc_score(f.label, model.predict_proba(f[columns])[:, 1])
                                      for name, f in tests.items()})
    result = pd.DataFrame(rows).round(3)
    result.to_csv(REPORTS / "format_trap_after.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
