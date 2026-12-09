"""Tests for reelmo.final_test (synthetic data only)."""
import numpy as np

from reelmo.baselines import ALPHAS, _baseline_fold
from reelmo.final_test import baseline_test_fold, sequence_test_fold
from reelmo.sequence import GRUConfig
from reelmo.solvers import REFERENCE

from test_sequence import SMALL, toy


def arrays_of(seed=0):
    X, Y, movie, run, start, slices = toy(n_movies=6, seed=seed)
    return {"X": X, "Y": Y, "movie": movie, "run": run, "start": start}, slices


def test_ridge_is_trained_on_the_working_movies_only():
    a, _ = arrays_of()
    test = ("m4", "m5")
    got = baseline_test_fold(a, ("m4", test, ALPHAS, REFERENCE))
    # the same as cross-validation on the working movies plus m4 alone
    rows = a["movie"] != "m5"
    want = _baseline_fold({"X": a["X"][rows], "Y": a["Y"][rows], "movies": a["movie"][rows]}, ("m4", ALPHAS, REFERENCE))
    assert got[2] == want[2] and np.allclose(got[4], want[4]) and np.allclose(got[1], want[1])
    # nothing about the other test movie, and no target of any test movie, reaches the result
    b = {k: v.copy() for k, v in a.items()}
    b["X"][b["movie"] == "m5"] += 100.0
    b["Y"][np.isin(b["movie"], test)] += 100.0
    again = baseline_test_fold(b, ("m4", test, ALPHAS, REFERENCE))
    assert again[2] == got[2] and np.array_equal(again[4], got[4]) and np.array_equal(again[1], got[1])


def test_gru_is_trained_on_the_working_movies_only():
    a, slices = arrays_of()
    test = ("m4", "m5")
    task = ("m4", test, slices, SMALL, (0,), tuple(ALPHAS), 5, 1, REFERENCE)
    got = sequence_test_fold(a, task)
    b = {k: v.copy() for k, v in a.items()}
    b["X"][b["movie"] == "m5"] += 100.0
    b["Y"][np.isin(b["movie"], test)] += 100.0
    again = sequence_test_fold(b, task)
    assert got["gru"].shape == (1, int((a["movie"] == "m4").sum()), a["Y"].shape[1])
    assert again["epochs"] == got["epochs"] and np.array_equal(again["gru"], got["gru"])
    assert isinstance(SMALL, GRUConfig)
