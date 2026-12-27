"""Store visitor feedback for later review. Nothing here trains a model."""
import csv
import datetime
import threading
import uuid

from src.config import ROOT

FOLDER = ROOT / "data" / "feedback"
COLUMNS = ["id", "time", "answer", "fake_probability", "verdict", "photo_saved", "reviewed_label"]
LOCK = threading.Lock()


def save_feedback(result, answer, consent, folder=FOLDER):
    """Log the answer. The face crop is kept only with consent."""
    entry, keep = uuid.uuid4().hex, bool(consent and result.face is not None)
    with LOCK:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)      # private to this user
        if keep:
            (folder / "faces").mkdir(exist_ok=True)
            result.face.save(folder / "faces" / f"{entry}.png")
        path = folder / "queue.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(COLUMNS)
            # reviewed_label stays empty until the project owner fills in 0 (real) or 1 (fake)
            writer.writerow([entry, datetime.datetime.now().isoformat(timespec="seconds"), answer,
                             round(result.fake_probability, 4), result.verdict, keep, ""])
    return keep
