"""Tests for reelmo.parallel: running folds on several processes must not change any result."""
import time

import numpy as np
import pytest

import reelmo.parallel as par
from reelmo.baselines import lomo_cv
from reelmo.parallel import map_folds
from reelmo.sequence import GRUConfig, lomo_cv_sequence

from test_sequence import toy


def _row_sum(arrays, task):
    time.sleep(0.05 * (3 - task))                 # later tasks finish first
    return task, float(arrays["X"][task].sum()) + arrays["offset"]


def _try_to_write(arrays, task):
    arrays["X"][0, 0] = 1.0


def _fail(arrays, task):
    raise RuntimeError(f"fold {task} failed")


@pytest.fixture
def share_everything(monkeypatch):
    """Send even tiny arrays through shared memory, so the tests exercise that path."""
    monkeypatch.setattr(par, "SHARE_BYTES", 0)


def test_map_folds_keeps_task_order_and_matches_the_serial_loop(share_everything):
    arrays = {"X": np.arange(12.0).reshape(4, 3), "offset": 0.5}
    serial = map_folds(_row_sum, range(4), arrays, n_jobs=1)
    seen = []
    parallel = map_folds(_row_sum, range(4), arrays, n_jobs=3, on_result=lambda i, r: seen.append(i))
    assert parallel == serial == [(i, float(arrays["X"][i].sum()) + 0.5) for i in range(4)]
    assert sorted(seen) == [0, 1, 2, 3]


def test_workers_cannot_modify_the_shared_arrays(share_everything):
    X = np.zeros((2, 2))
    with pytest.raises(ValueError, match="read-only"):
        map_folds(_try_to_write, range(2), {"X": X}, n_jobs=2)
    assert (X == 0).all()


def test_a_failing_fold_raises_in_the_caller(share_everything):
    with pytest.raises(RuntimeError, match="failed"):
        map_folds(_fail, range(2), {"X": np.zeros(3)}, n_jobs=2)


def test_baselines_are_identical_in_parallel(share_everything):
    rng = np.random.default_rng(0)
    movies = np.repeat(["a", "b", "c", "d"], 30)
    X = rng.normal(size=(120, 200)).astype(np.float32)          # fewer rows than features, as in the real data
    Y = X[:, :5] @ rng.normal(size=(5, 3)) + 0.1 * rng.normal(size=(120, 3))
    serial = lomo_cv(X, Y, movies, alphas=(1.0, 100.0, 1e4))
    done = []
    parallel = lomo_cv(X, Y, movies, alphas=(1.0, 100.0, 1e4), n_jobs=2, progress=lambda m, a: done.append(m))
    assert np.array_equal(serial.pred_ridge, parallel.pred_ridge)
    assert np.array_equal(serial.pred_mean, parallel.pred_mean)
    assert serial.alpha == parallel.alpha and sorted(done) == ["a", "b", "c", "d"]
    assert all(np.array_equal(serial.inner_mse[m], parallel.inner_mse[m]) for m in serial.movies)


def test_gru_and_controls_are_the_same_in_parallel(share_everything):
    X, Y, movie, run, start, slices = toy()
    kw = dict(cfg=GRUConfig(hidden=8, dropout=0.1, lr=1e-2, max_epochs=30, n_components=3),
              seeds=(0, 1), alphas=(1.0, 100.0))
    serial = lomo_cv_sequence(X, Y, movie, run, start, slices, **kw)
    parallel = lomo_cv_sequence(X, Y, movie, run, start, slices, n_jobs=2, **kw)
    assert serial.epochs == parallel.epochs and serial.alpha == parallel.alpha
    assert np.array_equal(serial.pred_ridge_small, parallel.pred_ridge_small)
    # the networks run on one thread per worker, which can change the last digits
    assert np.allclose(serial.pred_gru_seeds, parallel.pred_gru_seeds, rtol=0, atol=1e-6)
    assert np.allclose(serial.pred_nomem, parallel.pred_nomem, rtol=0, atol=1e-6)
