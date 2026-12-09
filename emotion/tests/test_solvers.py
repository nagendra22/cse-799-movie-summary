"""Tests for reelmo.solvers: every setting against the numpy 64-bit reference (synthetic data; fast)."""
import pickle

import numpy as np
import pytest

from reelmo.baselines import lomo_cv, ridge_path
from reelmo.sequence import _pca, fit_reducer, lomo_cv_sequence, GRUConfig
from reelmo.solvers import REFERENCE, Solver, choose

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


def tall(n=700, p=600, k=3, n_test=9, seed=1):
    """More rows than features, with many features, as with one kind of input on its own."""
    rng = np.random.default_rng(seed)
    scale = 10.0 ** rng.uniform(-2, 2, size=p)
    X, Xte = rng.normal(size=(n, p)) * scale + scale, rng.normal(size=(n_test, p)) * scale + scale
    Y = (X / scale)[:, :5] @ rng.normal(size=(5, k)) + 0.1 * rng.normal(size=(n, k))
    return X, Y, Xte


@pytest.mark.parametrize("device", DEVICES)
def test_many_features_and_more_rows_torch_64_bit_matches_the_reference(device):
    X, Y, Xte = tall()
    alphas = [0.5, 10.0, 1e4]
    want = ridge_path(X, Y, Xte, alphas)
    got = ridge_path(X, Y, Xte, alphas, Solver("torch", "float64", device))
    assert got.dtype == np.float64 and got.shape == want.shape == (3, 9, 3)
    assert np.allclose(got, want, rtol=1e-7, atol=1e-9)
    assert not np.array_equal(got, want)                    # it really did take the other route


@pytest.mark.parametrize("device", DEVICES)
def test_many_features_and_more_rows_torch_32_bit_is_close_to_the_reference(device):
    X, Y, Xte = tall()
    X, Xte = np.hstack([X, np.ones((len(X), 1))]), np.hstack([Xte, np.ones((len(Xte), 1))])   # a constant feature
    alphas = [10.0, 1e4]
    want = ridge_path(X, Y, Xte, alphas)
    X32, Xte32 = X.astype(np.float32), Xte.astype(np.float32)
    X0 = X32.copy()
    X32.flags.writeable = False
    got = ridge_path(X32, Y, Xte32, alphas, Solver("torch", "float32", device))
    assert np.isfinite(got).all() and np.array_equal(X32, X0)
    assert np.abs(got - want).max() < 1e-3 * np.abs(want).max()


def test_more_rows_than_features_and_few_features_uses_the_reference_code():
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


# ------------------------------------------------- the compression used by the GRU

def same_up_to_sign(W, want, tol):
    """Each column of W equals the matching column of `want` or its negative."""
    sign = np.sign((W * want).sum(axis=0))
    return np.abs(W * sign - want).max() < tol


def spiked(n, p, k=4, seed=0):
    """Centred data with k clearly separated strong directions (so the top components are well defined)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, k)) * [9.0, 6.0, 4.0, 2.5][:k] @ rng.normal(size=(k, p)) + 0.1 * rng.normal(size=(n, p))
    return A - A.mean(axis=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(60, 20), (20, 60)])        # more rows than features, and fewer
def test_pca_with_torch_matches_the_reference_up_to_sign(device, shape):
    A = spiked(*shape)
    W, sd = _pca(A, 4)
    W64, sd64 = _pca(A, 4, Solver("torch", "float64", device))
    assert W64.dtype == sd64.dtype == np.float64 and W64.shape == W.shape == (shape[1], 4)
    assert same_up_to_sign(W64, W, 1e-8) and np.allclose(sd64, sd, rtol=1e-9)
    W32, sd32 = _pca(A, 4, Solver("torch", "float32", device))
    assert W32.dtype == np.float64 and same_up_to_sign(W32, W, 1e-3) and np.allclose(sd32, sd, rtol=1e-4)
    assert not np.array_equal(sd32, sd)                     # it really did take the other route


def test_fit_reducer_with_32_bit_gives_the_same_inputs_up_to_sign():
    rng = np.random.default_rng(1)
    X = np.concatenate([spiked(50, 30, seed=2) * 100 + 7, rng.normal(size=(50, 3))], axis=1).astype(np.float32)
    slices = {"a": slice(0, 30), "global": slice(30, 33)}
    want = fit_reducer(X, slices, 3).transform(X)
    got = fit_reducer(X, slices, 3, solver=Solver("torch", "float32")).transform(X)
    assert got.shape == want.shape == (50, 6)
    assert same_up_to_sign(got[:, :3], want[:, :3], 1e-3)
    assert np.array_equal(got[:, 3:], want[:, 3:])          # the uncompressed block does not use the solver


def test_lomo_cv_sequence_takes_a_solver_and_is_the_same_in_parallel():
    rng = np.random.default_rng(3)
    movie = np.repeat(np.array(["a", "b", "c", "d"]), 12)
    run, start = np.zeros(48, np.int16), np.tile(np.arange(12) * 30, 4)
    X = np.concatenate([spiked(48, 20, seed=4), rng.normal(size=(48, 2))], axis=1).astype(np.float32)
    Y = X[:, :2] @ rng.normal(size=(2, 3)) + 0.1 * rng.normal(size=(48, 3))
    slices = {"a": slice(0, 20), "global": slice(20, 22)}
    kw = dict(cfg=GRUConfig(hidden=4, max_epochs=5, n_components=3), seeds=(0,), alphas=(1.0, 100.0),
              solver=Solver("torch", "float32"))
    serial = lomo_cv_sequence(X, Y, movie, run, start, slices, **kw)
    parallel = lomo_cv_sequence(X, Y, movie, run, start, slices, n_jobs=2, **kw)
    assert np.isfinite(serial.pred_gru).all() and serial.pred_gru.shape == Y.shape
    assert np.allclose(serial.pred_gru, parallel.pred_gru, atol=1e-5)
    assert np.allclose(serial.pred_ridge_small, parallel.pred_ridge_small, atol=1e-5)


def test_the_scripts_run_in_32_bit_unless_told_otherwise():
    fast = choose()
    assert (fast.backend, fast.precision) == ("torch", "float32")
    assert fast.device == ("cuda" if torch.cuda.is_available() else "cpu")
    assert choose("numpy") == REFERENCE                      # the reference is one option away
    assert choose("torch", "64", "cpu") == Solver("torch", "float64", "cpu")
    assert choose(device="cpu") == Solver("torch", "float32", "cpu")
    with pytest.raises(ValueError, match="64-bit on the CPU only"):
        choose("numpy", "32")
