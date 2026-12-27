"""Cut out faces, drop unsuitable images, and save the final training crops.

Run after detect_faces:  python -m src.data.crop_faces
Writes data/processed/faces/*.jpg and data/processed/crops.csv
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from PIL import Image

from src.config import PROCESSED, load_config
from src.data.image_table import resolve
from src.data.standardise import square_crop_box, standardise

FACES = PROCESSED / "faces"
EDITED = ["inpainting", "insight"]   # fakes made by changing part of a real photo


def match_resolution(faces):
    """Shrink text2img faces so their size distribution equals the real one.

    The k-th largest fake gets at most the size of the equally ranked real face.
    """
    faces["work_side"] = faces.crop_side
    for split in faces.split.unique():
        real = np.sort(faces.crop_side[(faces.source == "wiki") & (faces.split == split)])
        fake = (faces.source == "text2img") & (faces.split == split)
        if len(real) and fake.any():
            target = np.quantile(real, faces.crop_side[fake].rank(pct=True, method="first"))
            faces.loc[fake, "work_side"] = np.minimum(faces.crop_side[fake], target.astype(int))
    return faces


def filter_faces(faces, config):
    """Apply every rule that needs no pixels. Returns kept rows and a drop report."""
    side = np.maximum(faces.x2 - faces.x1, faces.y2 - faces.y1)
    source_colour = faces.set_index("path").colour.reindex(faces.source_photo).fillna(0).values
    gray = np.minimum(faces.colour, source_colour) < config["min_colourfulness"]
    reason = np.select([faces.x1.isna(), side < config["min_face_side"], gray],
                       ["no face", "face too small", "grayscale"], "kept")
    report = pd.crosstab(faces.source, reason)
    return faces[reason == "kept"].copy(), report


def crop_one(row, config):
    """Save one crop; for edited fakes also measure how much the face changed."""
    size = (row["target_width"], row["target_height"])
    box = square_crop_box([row[k] for k in ("x1", "y1", "x2", "y2")], size, config["crop_scale"])

    def load(path, round_tripped):
        with Image.open(resolve(path)) as raw:
            return standardise(raw, size, round_tripped, config).crop(box)

    crop, change = load(row["path"], row["round_tripped"]), np.nan
    if row["source"] in EDITED:
        original = load(row["source_photo"], False)
        change = np.abs(np.asarray(crop, float) - np.asarray(original, float)).mean()
    if row["work_side"] < crop.width:
        crop = crop.resize((row["work_side"],) * 2, Image.BICUBIC)
    output = config["output_size"]
    crop = crop.resize((output, output), Image.BICUBIC)
    target = FACES / row["file"]
    crop.save(target, "JPEG", quality=config["output_jpeg_quality"], subsampling="4:4:4")
    return change


def is_unchanged(kept, config):
    """True for edited fakes whose cropped face is (nearly) the original one."""
    return kept.face_change < kept.source.map(config["min_face_change"])


def main():
    config = load_config("faces")
    faces = pd.read_csv(PROCESSED / "faces.csv", dtype={"person": str})
    kept, report = filter_faces(faces, config)
    kept["crop_side"] = [
        (lambda b: b[2] - b[0])(square_crop_box((r.x1, r.y1, r.x2, r.y2),
                                                (r.target_width, r.target_height), config["crop_scale"]))
        for r in kept.itertuples()]
    kept = match_resolution(kept)
    kept["file"] = kept.source + "/" + kept.path.str.split("/").str[-1]
    for source in kept.source.unique():
        (FACES / source).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=24) as pool:
        kept["face_change"] = list(pool.map(partial(crop_one, config=config),
                                            kept.to_dict("records"), chunksize=100))
    unchanged = is_unchanged(kept, config)
    report["face not altered"] = kept[unchanged].source.value_counts()
    report["kept"] = kept[~unchanged].source.value_counts()
    kept.to_csv(PROCESSED / "crops_all.csv", index=False)
    kept[~unchanged].to_csv(PROCESSED / "crops.csv", index=False)
    print(report.fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
