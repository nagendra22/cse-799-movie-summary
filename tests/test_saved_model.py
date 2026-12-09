"""Tests for reelmo.saved_model (synthetic data only)."""
import numpy as np
import pytest

from reelmo import saved_model
from reelmo.baselines import _baseline_fold, ALPHAS
from reelmo.sequence import _sequence_fold, run_sequences
from reelmo.solvers import REFERENCE

from test_sequence import SMALL, toy


def test_saved_model_predicts_like_a_cross_validation_fold_and_survives_the_file(tmp_path):
    X, Y, movie, run, start, _ = toy(n_movies=5)
    slices = {"text": slice(0, X.shape[1])}
    tr, te = movie != "m4", movie == "m4"
    model = saved_model.fit(X[tr], Y[tr], movie[tr], run[tr], start[tr], slices, {"note": "toy"}, cfg=SMALL, seeds=(0, 1))
    seqs = run_sequences(movie[te], run[te], start[te])
    got = model.predict(X[te], seqs)
    # the same numbers as holding m4 out in the cross-validation
    ridge = _baseline_fold({"X": X, "Y": Y, "movies": movie}, ("m4", ALPHAS, REFERENCE))
    fold = _sequence_fold({"X": X, "Y": Y, "movie": movie, "run": run, "start": start},
                          ("m4", slices, SMALL, (0, 1), tuple(ALPHAS), 5, 1, REFERENCE))
    assert model.meta["ridge_penalty"] == ridge[2] and model.meta["gru_epochs"] == fold["epochs"]["gru"]
    assert np.allclose(got["ridge"], ridge[4], atol=1e-8)
    assert np.allclose(got["gru"], fold["gru"].mean(axis=0), atol=1e-6)
    assert np.allclose(got["average"], (got["ridge"] + got["gru"]) / 2)
    # written and read back: the same predictions
    saved_model.save(model, tmp_path / "m.npz")
    back = saved_model.load(tmp_path / "m.npz")
    again = back.predict(X[te], seqs)
    assert back.meta == model.meta and all(np.array_equal(again[k], got[k]) for k in got)


def test_fit_refuses_more_than_one_block():
    X, Y, movie, run, start, slices = toy()
    with pytest.raises(ValueError):
        saved_model.fit(X, Y, movie, run, start, slices, {})


def test_subtitle_windows_drops_the_last_partial_window():
    cues = [(0.0, 2.0, "a"), (61.0, 62.0, "b")]
    starts, X, speech = saved_model.subtitle_windows(cues, np.array([[1.0, 0.0], [0.0, 1.0]]), 95, 30)
    assert starts.tolist() == [0, 30, 60] and X.shape == (3, 2)
    assert speech[1] == 0 and (X[1] == 0).all() and X[0, 0] > 0 and X[2, 1] > 0
