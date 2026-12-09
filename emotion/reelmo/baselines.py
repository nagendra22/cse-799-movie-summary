"""Emotion baselines with leave-one-movie-out cross-validation.

Two models, both evaluated only on movies they were not trained on:

* predict-the-mean: every window of the held-out movie gets the mean of each emotion
  over the training movies;
* ridge regression on the window features, one model for all 20 emotions.

Everything that is fitted (feature standardisation, the ridge weights, the choice of
the ridge penalty) uses the training movies only. The penalty is chosen by an inner
loop that holds out whole training movies (at most 5 groups of movies), so the held-out
movie is never seen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parallel import map_folds
from .solvers import MANY_FEATURES, REFERENCE, ridge_path_columns, ridge_path_rows

ALPHAS = tuple(np.logspace(1, 7, 13))


def pearson_columns(y, p):
    """Pearson r between matching columns of y and p; NaN where either column is constant."""
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    yc, pc = y - y.mean(axis=0), p - p.mean(axis=0)
    den = np.sqrt((yc ** 2).sum(axis=0) * (pc ** 2).sum(axis=0))
    constant = (np.ptp(y, axis=0) < 1e-12) | (np.ptp(p, axis=0) < 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (yc * pc).sum(axis=0) / den
    r[constant] = np.nan
    return r


def rmse_columns(y, p):
    return np.sqrt(((np.asarray(y, np.float64) - np.asarray(p, np.float64)) ** 2).mean(axis=0))


def ridge_path(X_train, Y_train, X_test, alphas, solver=REFERENCE):
    """Ridge predictions for X_test at every penalty in `alphas`: (n_alphas, n_test, n_targets).

    Features are z-scored with the training mean and sd; the intercept is the training
    mean of each target and is not penalised. One decomposition serves all penalties:
    an SVD when there are more rows than features, otherwise the (much smaller)
    rows-by-rows matrix A A' is decomposed, which gives the same predictions.

    `solver` (see reelmo.solvers) chooses how the large cases are computed. The default is
    numpy in 64-bit, the code below. With more rows than features and only a few features
    (fewer than MANY_FEATURES) the SVD is small, and the code below is always used.
    """
    if not solver.is_reference:
        n, p = np.shape(X_train)
        if n <= p:
            return ridge_path_rows(X_train, Y_train, X_test, alphas, solver)
        if p >= MANY_FEATURES:
            return ridge_path_columns(X_train, Y_train, X_test, alphas, solver)
    X_train, X_test = np.asarray(X_train, np.float64), np.asarray(X_test, np.float64)
    Y_train = np.asarray(Y_train, np.float64)
    mu, sd = X_train.mean(axis=0), X_train.std(axis=0)
    sd[sd < 1e-12] = 1.0
    y_mean = Y_train.mean(axis=0)
    A, B, Yc = (X_train - mu) / sd, (X_test - mu) / sd, Y_train - y_mean
    if A.shape[0] > A.shape[1]:
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        left, mid, shrink = B @ Vt.T, U.T @ Yc, lambda a: s / (s ** 2 + a)
    else:
        lam, Q = np.linalg.eigh(A @ A.T)
        lam = np.clip(lam, 0.0, None)
        left, mid, shrink = (B @ A.T) @ Q, Q.T @ Yc, lambda a: 1.0 / (lam + a)
    return np.stack([left @ (shrink(a)[:, None] * mid) + y_mean for a in alphas])


def movie_folds(movies):
    """Yield (held-out movie, train mask, test mask); a movie is never on both sides."""
    movies = np.asarray(movies)
    for m in sorted(set(movies.tolist())):
        test = movies == m
        yield m, ~test, test


def group_folds(movies, max_folds=5):
    """Yield (train mask, validation mask) for at most `max_folds` groups of whole movies.

    With `max_folds` movies or fewer this is leave-one-movie-out. With more, the movies
    (sorted by name) are dealt into `max_folds` groups in turn. A movie is never split.
    """
    movies = np.asarray(movies)
    names = sorted(set(movies.tolist()))
    k = min(max_folds, len(names))
    if k < 2:
        raise ValueError("need at least 2 movies to make folds")
    for f in range(k):
        val = np.isin(movies, names[f::k])
        yield ~val, val


def select_alpha(X, Y, movies, alphas=ALPHAS, max_folds=5, solver=REFERENCE):
    """Penalty with the lowest mean squared error when whole movies are held out.

    Uses group_folds over these movies (leave-one-movie-out when there are at most
    `max_folds`). Returns (best alpha, mse) where mse has shape (n_alphas, n_folds).
    """
    movies = np.asarray(movies)
    if len(set(movies.tolist())) < 2:
        raise ValueError("need at least 2 training movies to choose the ridge penalty")
    mse = np.stack([((ridge_path(X[tr], Y[tr], X[va], alphas, solver) - Y[va]) ** 2).mean(axis=(1, 2))
                    for tr, va in group_folds(movies, max_folds)], axis=1)
    return alphas[int(np.argmin(mse.mean(axis=1)))], mse


@dataclass
class CVResult:
    movies: tuple            # held-out movies, in fold order
    pred_mean: np.ndarray    # (N, K) held-out predictions of predict-the-mean
    pred_ridge: np.ndarray   # (N, K) held-out predictions of ridge
    alpha: dict              # held-out movie -> ridge penalty chosen on the training movies
    inner_mse: dict          # held-out movie -> (n_alphas, n_inner_folds) inner-loop MSE


def _baseline_fold(arrays, task):
    """One held-out movie: (movie, training mean, penalty, inner-loop MSE, ridge predictions)."""
    m, alphas, solver = task
    X, Y, movies = arrays["X"], arrays["Y"], arrays["movies"]
    te = movies == m
    Xtr, Ytr = X[~te], Y[~te]
    alpha, inner = select_alpha(Xtr, Ytr, movies[~te], alphas, solver=solver)
    return m, Ytr.mean(axis=0), alpha, inner, ridge_path(Xtr, Ytr, X[te], [alpha], solver)[0]


def lomo_cv(X, Y, movies, alphas=ALPHAS, n_jobs=1, progress=None, solver=REFERENCE):
    """Leave-one-movie-out predictions for both baselines. Rows keep the order of X.

    `n_jobs` held-out movies are computed at the same time (same results, see
    reelmo.parallel). `progress(movie, penalty)` is called as each movie finishes.
    `solver` chooses how ridge is computed (see reelmo.solvers; default numpy, 64-bit).
    """
    movies = np.asarray(movies)
    Y = np.asarray(Y, np.float64)
    names = tuple(sorted(set(movies.tolist())))
    if len(names) < 3:
        raise ValueError("need at least 3 movies: 1 held out and 2 to choose the ridge penalty")
    pred_mean, pred_ridge = np.empty(Y.shape), np.empty(Y.shape)
    alpha, inner = {}, {}
    folds = map_folds(_baseline_fold, [(m, alphas, solver) for m in names], {"X": X, "Y": Y, "movies": movies},
                      n_jobs, (lambda i, r: progress(r[0], r[2])) if progress else None)
    for m, mean, a, mse, pred in folds:
        te = movies == m
        pred_mean[te], pred_ridge[te], alpha[m], inner[m] = mean, pred, a, mse
    return CVResult(names, pred_mean, pred_ridge, alpha, inner)


def bootstrap_mean_ci(values, n_boot=10000, level=0.95, seed=0):
    """(mean, low, high): percentile interval for the mean, resampling the values.

    Meant for one value per held-out movie, so the interval reflects movie-to-movie
    variation. NaNs are dropped.
    """
    v = np.asarray(values, np.float64)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        raise ValueError("need at least 2 values for a bootstrap interval")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(v.mean()), float(lo), float(hi)


def circular_shift_p(y, p, min_shift=10):
    """One-sided p-value per column for r(y, p) against circularly shifted predictions.

    Windows next to each other are similar, so an ordinary p-value for r would be far too
    optimistic. Rolling the predictions along the movie by every offset of at least
    `min_shift` windows keeps their shape over time but breaks the alignment with y.
    NaN where r is undefined.
    """
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    r = pearson_columns(y, p)
    shifts = range(min_shift, len(y) - min_shift + 1)
    if len(shifts) < 20:
        raise ValueError(f"only {len(shifts)} shifts available; too few windows for this test")
    null = np.stack([pearson_columns(y, np.roll(p, k, axis=0)) for k in shifts])
    pval = (1 + (null >= r).sum(axis=0)) / (1 + len(shifts))
    return np.where(np.isnan(r), np.nan, pval)
