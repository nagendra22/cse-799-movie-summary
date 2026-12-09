"""The final test: models trained on the working movies only, each test movie predicted once.

A test movie is handled exactly like a held-out movie in the cross-validation (same fold
functions), except that the other test movies are removed first, so the training side is
always the working movies and nothing else. The targets of the test movie are blanked
before the fold function sees them.
"""
from __future__ import annotations

import numpy as np

from .baselines import _baseline_fold
from .sequence import _sequence_fold


def _one_test_movie(arrays, m, test):
    """The rows of the working movies and of test movie `m`, with m's targets set to zero."""
    movie = arrays["movie"]
    if m not in test:
        raise ValueError(f"{m} is not a test movie")
    rows = np.flatnonzero(~np.isin(movie, test) | (movie == m))
    out = {k: arrays[k][rows] for k in ("X", "movie", "run", "start")}
    out["Y"] = np.array(arrays["Y"][rows], np.float64)
    out["Y"][out["movie"] == m] = 0.0
    return out


def baseline_test_fold(arrays, task):
    """(movie, training mean, penalty, inner-loop MSE, ridge predictions) for one test movie."""
    m, test, alphas, solver = task
    a = _one_test_movie(arrays, m, test)
    return _baseline_fold({"X": a["X"], "Y": a["Y"], "movies": a["movie"]}, (m, alphas, solver))


def sequence_test_fold(arrays, task):
    """The result of reelmo.sequence._sequence_fold for one test movie."""
    m, test, *rest = task
    return _sequence_fold(_one_test_movie(arrays, m, test), (m, *rest))
