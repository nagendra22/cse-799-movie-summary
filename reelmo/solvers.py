"""Where, and in which precision, the heavy step of ridge regression is computed.

With fewer rows than features, ridge decomposes the rows-by-rows matrix A A'. On all
features that one step is nearly all of the running time and the memory peak. This
module is the only place that knows about precision and devices:

* numpy, 64-bit, on the CPU is the reference: the default of every function in the
  library, and `baselines.ridge_path` keeps that code as it was. It is what the faster
  settings are checked against.
* PyTorch can do the same step in 32-bit (about half the time and memory) or on a GPU
  (`device="cuda"`). numpy cannot: `np.linalg.eigh` computes in 64-bit whatever it is
  given.

The compression used by the GRU (`sequence._pca`) decomposes a features-by-features or
rows-by-rows matrix in the same way; `pca_top` below is its PyTorch version.

A `Solver` is passed explicitly from the command line down to the fold; there is no
global setting. The scripts run in 32-bit unless told otherwise (see `choose`): on the
real data it gives the same ridge results and is several times faster.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Solver:
    backend: str = "numpy"        # "numpy" or "torch"
    precision: str = "float64"    # "float64" or "float32"
    device: str = "cpu"           # torch only: "cpu", "cuda", "cuda:0", ...

    def __post_init__(self):
        if self.backend not in ("numpy", "torch"):
            raise ValueError(f"unknown backend {self.backend!r}: use 'numpy' or 'torch'")
        if self.precision not in ("float64", "float32"):
            raise ValueError(f"unknown precision {self.precision!r}: use 'float64' or 'float32'")
        if self.backend == "numpy" and (self.precision, self.device) != ("float64", "cpu"):
            raise ValueError("the numpy backend is 64-bit on the CPU only (numpy decomposes in 64-bit "
                             "whatever it is given); use backend='torch' for 32-bit or a GPU")

    @property
    def is_reference(self):
        return self.backend == "numpy"

    def describe(self):
        return f"{self.backend}, {self.precision[5:]}-bit, {self.device}"


REFERENCE = Solver()


def choose(backend=None, precision=None, device=None):
    """The setting the scripts run with. Anything not given gets the fast choice.

    With nothing given: PyTorch, 32-bit, on the NVIDIA GPU if this machine has one,
    otherwise on the CPU. `backend="numpy"` gives the 64-bit reference. `precision` is
    "64" or "32"; `device` is "cpu", "cuda", ...
    """
    backend = backend or "torch"
    if backend == "numpy":
        return Solver("numpy", f"float{precision or '64'}", device or "cpu")
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return Solver(backend, f"float{precision or '32'}", device)


MANY_FEATURES = 512       # with more rows than features: from this many features on, use PyTorch


def ridge_path_rows(X_train, Y_train, X_test, alphas, solver):
    """The rows-by-rows branch of `baselines.ridge_path`, computed with PyTorch.

    Same calculation and same return value (float64, (n_alphas, n_test, n_targets)). The
    training mean and sd of each feature are always computed in 64-bit; the standardised
    features, the two matrix products and the decomposition use `solver.precision` on
    `solver.device`; the small final step per penalty is done in 64-bit with numpy.
    The inputs are not modified.
    """
    import torch                                  # only needed for this backend

    f = np.dtype(solver.precision)
    X_train, X_test = np.asarray(X_train), np.asarray(X_test)
    Y_train = np.asarray(Y_train, np.float64)
    mu, sd = X_train.mean(axis=0, dtype=np.float64), X_train.std(axis=0, dtype=np.float64)
    sd[sd < 1e-12] = 1.0
    y_mean = Y_train.mean(axis=0)

    def standardise(X):
        Z = X.astype(f)                           # always a copy
        Z -= mu.astype(f)
        Z /= sd.astype(f)
        return torch.from_numpy(Z).to(solver.device)

    with torch.no_grad():
        A, B = standardise(X_train), standardise(X_test)
        gram, cross = A @ A.T, B @ A.T
        del A, B                                  # not needed during the decomposition
        lam, Q = torch.linalg.eigh(gram)
        del gram
        left = (cross @ Q).double().cpu().numpy()
        mid = (Q.T @ torch.from_numpy((Y_train - y_mean).astype(f)).to(solver.device)).double().cpu().numpy()
        lam = np.clip(lam.double().cpu().numpy(), 0.0, None)
    return np.stack([left @ ((1.0 / (lam + a))[:, None] * mid) + y_mean for a in alphas])


def ridge_path_columns(X_train, Y_train, X_test, alphas, solver):
    """Ridge with more rows than features, computed with PyTorch: for inputs with many features.

    Same predictions and return value as the SVD branch of `baselines.ridge_path`, from the
    features-by-features matrix A'A (its eigenvalues are the squared singular values of A).
    Precision and device are used as in `ridge_path_rows`. The inputs are not modified.
    """
    import torch

    f = np.dtype(solver.precision)
    X_train, X_test = np.asarray(X_train), np.asarray(X_test)
    Y_train = np.asarray(Y_train, np.float64)
    mu, sd = X_train.mean(axis=0, dtype=np.float64), X_train.std(axis=0, dtype=np.float64)
    sd[sd < 1e-12] = 1.0
    y_mean = Y_train.mean(axis=0)

    def standardise(X):
        Z = X.astype(f)                           # always a copy
        Z -= mu.astype(f)
        Z /= sd.astype(f)
        return torch.from_numpy(Z).to(solver.device)

    with torch.no_grad():
        A, B = standardise(X_train), standardise(X_test)
        gram = A.T @ A
        xty = A.T @ torch.from_numpy((Y_train - y_mean).astype(f)).to(solver.device)
        del A
        lam, V = torch.linalg.eigh(gram)
        del gram
        left = (B @ V).double().cpu().numpy()
        mid = (V.T @ xty).double().cpu().numpy()
        lam = np.clip(lam.double().cpu().numpy(), 0.0, None)
    return np.stack([left @ ((1.0 / (lam + a))[:, None] * mid) + y_mean for a in alphas])


def pca_top(A, k, solver):
    """`sequence._pca` computed with PyTorch: the same full decomposition, then the top k.

    A is the centred (n, p) matrix. Returns (W, sd) as float64: the top-k principal
    directions (p, k) and the sd along each. The two matrix products and the
    decomposition use `solver.precision` on `solver.device`. A direction is only defined
    up to its sign, so a column of W can be the negative of the reference one.
    """
    import torch                                  # only needed for this backend

    n, p = A.shape
    with torch.no_grad():
        a = torch.from_numpy(np.asarray(A, np.dtype(solver.precision))).to(solver.device)
        if p <= n:
            lam, V = torch.linalg.eigh(a.T @ a)
            lam, W = lam.flip(0)[:k], V.flip(1)[:, :k]
        else:
            lam, U = torch.linalg.eigh(a @ a.T)
            lam, U = lam.flip(0)[:k], U.flip(1)[:, :k]
            W = a.T @ U / torch.sqrt(lam.clamp_min(1e-12))
        W, lam = W.double().cpu().numpy(), lam.double().cpu().numpy()
    return W, np.sqrt(np.clip(lam, 0.0, None) / n)
