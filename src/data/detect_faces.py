"""Find the largest face in every image with MTCNN on the GPU.

Run:  python -m src.data.detect_faces     (one process per GPU is fastest;
                                           rerun to resume after a stop)
      python -m src.data.detect_faces --limit 500     (quick pilot)
"""
import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.config import PROCESSED, load_config
from src.data.image_table import resolve
from src.data.standardise import colourfulness, letterbox, standardise

CHUNK = 3000   # images per saved part


class LetterboxedImages(Dataset):
    def __init__(self, table, config):
        self.rows, self.config = table.to_dict("records"), config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(resolve(row["path"])) as raw:
            image = standardise(raw, (row["target_width"], row["target_height"]),
                                row["round_tripped"], self.config)
        canvas, scale = letterbox(image, self.config["detector_canvas"])
        return i, torch.from_numpy(np.array(canvas)), scale, colourfulness(image)


def largest_face(boxes, scores, min_confidence):
    """Return (box, score, number of confident faces); box is None if there are none."""
    if boxes is None:
        return None, 0.0, 0
    keep = np.asarray(scores, float) >= min_confidence
    boxes, scores = np.asarray(boxes, float)[keep], np.asarray(scores, float)[keep]
    if len(boxes) == 0:
        return None, 0.0, 0
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    best = int(areas.argmax())
    return boxes[best], scores[best], len(boxes)


@torch.inference_mode()
def detect(table, config, device="cuda"):
    detector = MTCNN(keep_all=True, device=device, post_process=False, min_face_size=30)
    loader = DataLoader(LetterboxedImages(table, config), batch_size=config["batch_size"],
                        num_workers=config["workers"], pin_memory=True)
    rows = []
    for ids, canvases, scales, colours in loader:
        boxes, scores = detector.detect(canvases.to(device, non_blocking=True))
        for i, box, score, scale, colour in zip(ids.tolist(), boxes, scores, scales.tolist(), colours.tolist()):
            face, confidence, count = largest_face(box, score, config["min_confidence"])
            x1, y1, x2, y2 = face / scale if face is not None else [np.nan] * 4
            rows.append((i, x1, y1, x2, y2, confidence, count, colour))
    found = pd.DataFrame(rows, columns=["i", "x1", "y1", "x2", "y2", "confidence", "faces", "colour"])
    return table.reset_index(drop=True).join(found.set_index("i"))


def detect_chunk(chunk, config, part):
    """Process one chunk and save it, unless an earlier run already did."""
    if not part.exists():
        torch.set_num_threads(2)
        start = time.time()
        temporary = part.with_suffix(".tmp")
        detect(chunk, config).to_csv(temporary, index=False)
        temporary.rename(part)   # a part file is therefore always complete
        print(f"{part.name}: {len(chunk) / (time.time() - start):.0f} img/s", flush=True)
    return part


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="images per source, for a quick pilot")
    parser.add_argument("--shards", type=int, default=1, help="more than 1 is slower on a single GPU")
    args = parser.parse_args()
    table = pd.read_csv(PROCESSED / "image_table.csv", dtype={"person": str})
    if args.limit:
        table = table.groupby("source").sample(args.limit, random_state=0)
    table = table.sample(frac=1, random_state=0)   # mix sources so chunks take equal time
    config = load_config("faces")
    # Saved parts are reused only for the same images and the same settings.
    key = hashlib.sha256((repr(config) + "".join(table.path)).encode()).hexdigest()[:10]
    folder = PROCESSED / "face_parts" / key
    folder.mkdir(parents=True, exist_ok=True)
    chunks = [table.iloc[i:i + CHUNK] for i in range(0, len(table), CHUNK)]
    parts = [folder / f"{k:03d}.csv" for k in range(len(chunks))]
    print(f"{len(chunks)} chunks, {sum(p.exists() for p in parts)} already done", flush=True)
    with ProcessPoolExecutor(args.shards, mp_context=get_context("spawn")) as pool:
        done = list(pool.map(detect_chunk, chunks, [config] * len(chunks), parts))
    result = pd.concat([pd.read_csv(p, dtype={"person": str}) for p in done]).sort_values("path")
    assert len(result) == len(table)
    result.to_csv(PROCESSED / ("faces_pilot.csv" if args.limit else "faces.csv"), index=False)
    print(result.assign(found=result.x1.notna()).groupby("source").found.mean())
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
