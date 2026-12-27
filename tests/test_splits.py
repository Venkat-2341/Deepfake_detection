import pandas as pd
import pytest

from src.config import PROCESSED
from src.data.splits import assign_split, person_id

FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def test_person_id():
    assert person_id("19242061_1982-08-16_2009.jpg") == "19242061"


def test_split_is_repeatable_and_has_right_sizes():
    first = [assign_split(str(i), FRACTIONS, 42) for i in range(20000)]
    assert first == [assign_split(str(i), FRACTIONS, 42) for i in range(20000)]
    for name, fraction in FRACTIONS.items():
        assert first.count(name) / 20000 == pytest.approx(fraction, abs=0.02)


@pytest.fixture(scope="module")
def index():
    path = PROCESSED / "index.csv"
    if not path.exists():
        pytest.skip("run src.data.build_index first")
    return pd.read_csv(path, dtype={"person": str})


def test_no_person_in_two_splits(index):
    assert index.groupby("person").split.nunique().max() == 1


def test_every_source_is_complete(index):
    assert (index.groupby("source").size() == 30000).all()
