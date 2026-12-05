import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "make_split", Path(__file__).resolve().parents[1] / "scripts" / "make_split.py")
make_split = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_split)

NAMES = [f"movie-{i:02d}" for i in range(59)]


def test_split_is_disjoint_and_complete():
    dev, test = make_split.split_movies(NAMES)
    assert len(test) == 15 and len(dev) == 44
    assert not set(dev) & set(test)
    assert sorted(dev + test) == NAMES


def test_split_ignores_order_and_repeats():
    assert make_split.split_movies(NAMES) == make_split.split_movies(NAMES[::-1] + NAMES[:5])


def test_split_needs_movies_on_both_sides():
    with pytest.raises(ValueError):
        make_split.split_movies(NAMES[:15])


def test_saved_split_matches_the_rule():
    root = Path(__file__).resolve().parents[1] / "splits"
    if not (root / "test_movies.txt").exists():
        pytest.skip("no split saved")
    dev = (root / "dev_movies.txt").read_text().split()
    test = (root / "test_movies.txt").read_text().split()
    assert (dev, test) == make_split.split_movies(dev + test)
