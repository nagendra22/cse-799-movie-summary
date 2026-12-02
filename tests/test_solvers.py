"""Tests for reelmo.solvers: every setting against the numpy 64-bit reference (synthetic data; fast)."""
import pickle

import numpy as np
import pytest

from reelmo.baselines import lomo_cv, ridge_path
from reelmo.solvers import REFERENCE, Solver

torch = pytest.importorskip("torch")

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no NVIDIA GPU on this machine")
DEVICES = ["cpu", pytest.param("cuda", marks=needs_cuda)]


def wide(n=40, p=300, k=3, n_test=9, seed=0):
    """Fewer rows than features, as in the real data; features on very different scales."""
    rng = np.random.default_rng(seed)
    scale = 10.0 ** rng.uniform(-2, 2, size=p)
    X, Xte = rng.normal(size=(n, p)) * scale + scale, rng.normal(size=(n_test, p)) * scale + scale
    Y = (X / scale)[:, :5] @ rng.normal(size=(5, k)) + 0.1 * rng.normal(size=(n, k))
    return X, Y, Xte


def test_settings_are_checked_and_can_travel_to_worker_processes():
    assert REFERENCE == Solver("numpy", "float64", "cpu") and REFERENCE.is_reference
    assert not Solver("torch", "float32").is_reference
    assert Solver("torch", "float32", "cuda").describe() == "torch, 32-bit, cuda"
    with pytest.raises(ValueError, match="64-bit on the CPU only"):
        Solver("numpy", "float32")
    with pytest.raises(ValueError, match="64-bit on the CPU only"):
        Solver("numpy", "float64", "cuda")
    with pytest.raises(ValueError, match="unknown backend"):
        Solver("jax")
    with pytest.raises(ValueError, match="unknown precision"):
        Solver("torch", "float16")
    s = Solver("torch", "float32")
    assert pickle.loads(pickle.dumps(s)) == s


@pytest.mark.parametrize("device", DEVICES)
def test_torch_64_bit_matches_the_reference(device):
    X, Y, Xte = wide()
    alphas = [0.5, 10.0, 1e4]
    want = ridge_path(X, Y, Xte, alphas)
    got = ridge_path(X, Y, Xte, alphas, Solver("torch", "float64", device))
    assert got.dtype == np.float64 and got.shape == want.shape == (3, 9, 3)
    assert np.allclose(got, want, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_torch_32_bit_is_close_to_the_reference(device):
    X, Y, Xte = wide()
    alphas = [0.5, 10.0, 1e4]
    want = ridge_path(X, Y, Xte, alphas)
    got = ridge_path(X.astype(np.float32), Y, Xte.astype(np.float32), alphas, Solver("torch", "float32", device))
    assert got.dtype == np.float64 and np.isfinite(got).all()
    assert np.abs(got - want).max() < 1e-3 * np.abs(want).max()
    assert not np.array_equal(got, want)                    # it really did take the other route


def test_torch_route_does_not_modify_its_inputs_and_handles_constant_features():
    X, Y, Xte = wide()
    X, Xte = np.hstack([X, np.ones((len(X), 1))]).astype(np.float32), np.hstack([Xte, np.ones((len(Xte), 1))]).astype(np.float32)
    X0, Y0, Xte0 = X.copy(), Y.copy(), Xte.copy()
    X.flags.writeable = Xte.flags.writeable = False          # as in a worker process
    got = ridge_path(X, Y, Xte, [1.0], Solver("torch", "float32"))
    assert np.isfinite(got).all()
    assert np.array_equal(X, X0) and np.array_equal(Y, Y0) and np.array_equal(Xte, Xte0)


def test_more_rows_than_features_always_uses_the_reference_code():
    rng = np.random.default_rng(2)
    X, Y, Xte = rng.normal(size=(50, 6)), rng.normal(size=(50, 2)), rng.normal(size=(7, 6))
    assert np.array_equal(ridge_path(X, Y, Xte, [1.0, 100.0], Solver("torch", "float32")),
                          ridge_path(X, Y, Xte, [1.0, 100.0]))


def test_lomo_cv_with_32_bit_picks_the_same_penalties_and_is_the_same_in_parallel():
    rng = np.random.default_rng(0)
    movies = np.repeat(["a", "b", "c", "d"], 30)
    X = rng.normal(size=(120, 200)).astype(np.float32)
    Y = X[:, :5] @ rng.normal(size=(5, 3)) + 0.1 * rng.normal(size=(120, 3))
    alphas, s = (1.0, 100.0, 1e4), Solver("torch", "float32")
    ref = lomo_cv(X, Y, movies, alphas)
    serial = lomo_cv(X, Y, movies, alphas, solver=s)
    parallel = lomo_cv(X, Y, movies, alphas, n_jobs=2, solver=s)
    assert serial.alpha == ref.alpha == parallel.alpha
    assert np.array_equal(serial.pred_mean, ref.pred_mean)
    assert np.abs(serial.pred_ridge - ref.pred_ridge).max() < 1e-4
    assert np.array_equal(serial.pred_ridge, parallel.pred_ridge)
