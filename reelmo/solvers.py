"""Where, and in which precision, the heavy step of ridge regression is computed.

With fewer rows than features, ridge decomposes the rows-by-rows matrix A A'. On all
features that one step is nearly all of the running time and the memory peak. This
module is the only place that knows about precision and devices:

* numpy, 64-bit, on the CPU is the reference. It is the default everywhere, and
  `baselines.ridge_path` keeps that code as it was, so saved results stay reproducible.
* PyTorch can do the same step in 32-bit (about half the time and memory) or on a GPU
  (`device="cuda"`). numpy cannot: `np.linalg.eigh` computes in 64-bit whatever it is
  given.

A `Solver` is passed explicitly from the command line down to the fold; there is no
global setting.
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
