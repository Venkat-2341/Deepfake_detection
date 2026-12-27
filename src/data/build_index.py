"""Build data/processed/index.csv: one row per image with label, split and file facts.

Run:  python -m src.data.build_index
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from PIL import Image

from src.config import DFF_IMAGES, PROCESSED, load_config
from src.data.splits import assign_split, person_id


def describe(path):
    """Read file-level facts only. These must NOT be used by a real detector."""
    try:
        with Image.open(path) as image:
            image.load()
            table = getattr(image, "quantization", None) or {0: [0]}
            return {"width": image.width, "height": image.height, "mode": image.mode,
                    "file_bytes": path.stat().st_size, "jpeg_table_sum": sum(table[0]),
                    "readable": True}
    except Exception:
        return {"readable": False}


def build_index():
    config = load_config("data")
    rows, paths = [], []
    for source, info in config["sources"].items():
        for path in sorted((DFF_IMAGES / source).rglob("*.jpg")):
            person = person_id(path.name)
            split = assign_split(person, config["split_fractions"], config["seed"])
            rows.append({"path": str(path.relative_to(DFF_IMAGES)), "source": source,
                         "label": info["label"], "role": info["role"],
                         "person": person, "split": split})
            paths.append(path)
    with ProcessPoolExecutor(max_workers=16) as pool:
        facts = list(pool.map(describe, paths, chunksize=200))
    return pd.concat([pd.DataFrame(rows), pd.DataFrame(facts)], axis=1)


def main():
    index = build_index()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    index.to_csv(PROCESSED / "index.csv", index=False)
    print(index.groupby(["source", "split"]).size().unstack())
    print("people:", index.person.nunique(), "| unreadable:", (~index.readable).sum())


if __name__ == "__main__":
    main()
