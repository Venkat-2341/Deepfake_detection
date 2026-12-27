import pytest

from src.config import PROCESSED
from src.data.protocol import SET_NAMES, load_index, select

if not (PROCESSED / "source_matches.csv").exists():
    pytest.skip("run src.data.match_sources first", allow_module_level=True)


@pytest.fixture(scope="module")
def sets():
    index = load_index()
    return {name: select(name, index) for name in SET_NAMES}


def test_unseen_generator_never_reaches_training(sets):
    for name in ("train", "val"):
        assert "insight" not in set(sets[name].source)


def test_no_shared_people_between_seen_sets(sets):
    people = [set(sets[n].person) for n in ("train", "val", "test_seen")]
    assert not (people[0] & people[1] or people[0] & people[2] or people[1] & people[2])


def test_unseen_fakes_are_not_made_from_training_photos(sets):
    known = set(sets["train"].path) | set(sets["val"].path)
    for name in ("test_unseen", "test_unseen_strict"):
        fakes = sets[name][sets[name].label == 1]
        assert len(fakes) > 0 and fakes.match_path.notna().all()
        assert not known & set(fakes.match_path)


def test_every_set_has_both_classes(sets):
    assert all(frame.label.nunique() == 2 for frame in sets.values())
