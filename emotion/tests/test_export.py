"""Tests for reelmo.export (fast)."""
import json

import numpy as np

import pytest

from reelmo.export import curves_document, write_curves


def doc(values=None, starts=(0, 30, 60), film_seconds=95.5):
    values = np.arange(6, dtype=float).reshape(3, 2) / 7 if values is None else values
    return curves_document("film-2000", film_seconds, "some_method", "some/model", "0-9", ["joy", "fear"], starts, 30, values,
                           trained=True)


def test_document_keeps_the_values_as_given_and_names_every_window(tmp_path):
    d = doc()
    assert d["emotions"] == ["joy", "fear"] and d["film_seconds"] == 95.5 and d["window_seconds"] == 30
    assert d["trained"] is True and d["model"] == "some/model"
    assert [(w["start"], w["end"]) for w in d["windows"]] == [(0, 30), (30, 60), (60, 90)]
    assert d["windows"][2]["values"] == [round(4 / 7, 4), round(5 / 7, 4)]
    write_curves(tmp_path / "a" / "film.json", d)
    assert json.loads((tmp_path / "a" / "film.json").read_text()) == d


def test_negative_values_are_kept():
    assert doc(np.array([[-0.05, 0.1], [0, 0], [0, 0]]))["windows"][0]["values"] == [-0.05, 0.1]


@pytest.mark.parametrize("kwargs", [dict(values=np.zeros((3, 3))), dict(values=np.full((3, 2), np.nan)),
                                    dict(starts=(0, 30, 90)), dict(film_seconds=80)])
def test_refuses_wrong_shapes_missing_numbers_gaps_and_windows_past_the_end(kwargs):
    with pytest.raises(ValueError):
        doc(**kwargs)
