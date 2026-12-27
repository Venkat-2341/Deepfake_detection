"""Assign people, not images, to train / val / test.

Every DFF fake shares its file name with the real photo it came from. Splitting
by image would put near-copies of one person on both sides of the split.
"""
import hashlib


def person_id(filename):
    """'19242061_1982-08-16_2009.jpg' -> '19242061' (the IMDB-WIKI person ID)."""
    return filename.split("_")[0]


def assign_split(person, fractions, seed):
    """Map a person to a split by hashing, so the result never depends on order."""
    digest = hashlib.sha256(f"{seed}:{person}".encode()).hexdigest()
    position = int(digest[:12], 16) / 16**12
    if position < fractions["train"]:
        return "train"
    if position < fractions["train"] + fractions["val"]:
        return "val"
    return "test"
