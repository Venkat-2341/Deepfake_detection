"""List every image to process, with the size it should be restored to."""
import io

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from src.config import DFF_IMAGES, PROCESSED, ROOT
from src.data.protocol import load_index

FACES_140K = ROOT / "data" / "raw" / "faces140k"
COLUMNS = ["path", "source", "label", "split", "person", "source_photo",
           "target_width", "target_height", "round_tripped"]


def dff_table():
    index = load_index()
    # InsightFace: only test fakes whose true source photo is known.
    index = index[(index.source != "insight") | (index.match_split == "test")].copy()
    index["source_photo"] = index.path                       # wiki and text2img: itself
    edited = index.source == "inpainting"
    index.loc[edited, "source_photo"] = index.path[edited].str.replace("inpainting/", "wiki/")
    index.loc[index.source == "insight", "source_photo"] = index.match_path
    size = index.set_index("path")[["width", "height"]]
    index["target_width"] = size.width.reindex(index.source_photo).values
    index["target_height"] = size.height.reindex(index.source_photo).values
    index["round_tripped"] = index.source != "wiki"
    return index[COLUMNS]


def faces140k_table():
    """Unpack the 140k test split to JPEG files (bytes unchanged) and list them."""
    rows = []
    for shard in sorted(FACES_140K.glob("*.parquet")):
        for i, row in enumerate(pq.read_table(shard).to_pylist()):
            path = FACES_140K / "images" / f"{shard.stem}_{i:05d}.jpg"
            if not path.exists():
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(row["image"]["bytes"])
            width, height = Image.open(io.BytesIO(row["image"]["bytes"])).size
            source = "stylegan" if row["label"] == 1 else "ffhq"
            rows.append([f"faces140k/{path.name}", source, row["label"], "test", path.stem,
                         f"faces140k/{path.name}", width, height, False])
    return pd.DataFrame(rows, columns=COLUMNS)


def resolve(path):
    if path.startswith("faces140k/"):
        return FACES_140K / "images" / path.split("/")[1]
    return DFF_IMAGES / path


def build_table():
    return pd.concat([dff_table(), faces140k_table()], ignore_index=True)


if __name__ == "__main__":
    table = build_table()
    table.to_csv(PROCESSED / "image_table.csv", index=False)
    print(table.source.value_counts().to_string())
