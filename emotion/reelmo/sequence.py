"""A small GRU over the sequence of windows, with leave-one-movie-out cross-validation.

Ridge (reelmo.baselines) predicts every 30 s window on its own. The GRU here reads the
windows of a run in order, so its prediction for a window can use the earlier windows.

Pipeline for one held-out movie; everything is fitted on the training movies only:

1. compress the features (`fit_reducer`): principal components per feature block;
2. choose the number of training epochs (and, for the ridge control, the penalty) by
   holding out whole training movies (`reelmo.baselines.group_folds`);
3. refit the compression on all training movies, train the GRU with several random
   seeds for that many epochs, and average the predictions for the held-out movie.

Two controls use exactly the same compressed inputs:
* ridge                     -> does a difference come from the compression?
* the same network fed one window at a time (no memory)
                            -> does a difference come from memory of earlier windows?
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb

import numpy as np
import torch
from torch import nn

from .baselines import ALPHAS, bootstrap_mean_ci, group_folds, ridge_path
from .parallel import map_folds
from .solvers import REFERENCE, pca_top

RAW_BLOCKS = ("global",)      # few columns: standardised, not compressed


# ------------------------------------------------------------------------- compression

@dataclass
class Reducer:
    """Per block: (columns, training mean, training sd, projection or None, component sd)."""
    parts: list

    @property
    def n_out(self):
        return sum(len(scale) for *_, scale in self.parts)

    def transform(self, X):
        out = []
        for cols, mu, sd, W, scale in self.parts:
            A = (np.asarray(X[:, cols], np.float64) - mu) / sd
            out.append((A if W is None else A @ W) / scale)
        return np.concatenate(out, axis=1).astype(np.float32)


def _pca(A, k, solver=REFERENCE):
    """Top-k principal directions of the centred matrix A (n, p) and the sd along each.

    `solver` (see reelmo.solvers) chooses where and in which precision the decomposition
    is computed. The default is numpy in 64-bit, the code below.
    """
    if not solver.is_reference:
        return pca_top(A, k, solver)
    n, p = A.shape
    if p <= n:
        lam, V = np.linalg.eigh(A.T @ A)
        lam, W = lam[::-1][:k], V[:, ::-1][:, :k]
    else:
        lam, U = np.linalg.eigh(A @ A.T)
        lam, U = lam[::-1][:k], U[:, ::-1][:, :k]
        W = A.T @ U / np.sqrt(np.clip(lam, 1e-12, None))
    return W, np.sqrt(np.clip(lam, 0.0, None) / n)


def fit_reducer(X, feature_slices, n_components=16, raw_blocks=RAW_BLOCKS, solver=REFERENCE):
    """Fit the compression on the rows of X (pass training movies only).

    Each block is z-scored; blocks in `raw_blocks` are kept as they are, the others are
    replaced by their first `n_components` principal components, each scaled to unit
    variance. Columns that are constant in X are left at zero. `solver` chooses how the
    principal components are computed (see `_pca`); means and sds are always 64-bit.
    """
    parts = []
    for name, cols in feature_slices.items():
        A = np.asarray(X[:, cols], np.float64)
        mu, sd = A.mean(axis=0), A.std(axis=0)
        sd[sd < 1e-12] = 1.0
        if name in raw_blocks:
            parts.append((cols, mu, sd, None, np.ones(A.shape[1])))
            continue
        W, scale = _pca((A - mu) / sd, min(n_components, A.shape[1], len(A) - 1), solver)
        scale[scale < 1e-12] = 1.0
        parts.append((cols, mu, sd, W, scale))
    return Reducer(parts)


# --------------------------------------------------------------------------- sequences

def run_sequences(movie, run, start):
    """Row indices of each (movie, run), ordered in time. A sequence never crosses a run."""
    movie, run, start = np.asarray(movie), np.asarray(run), np.asarray(start)
    seqs = []
    for m in sorted(set(movie.tolist())):
        for r in sorted(set(run[movie == m].tolist())):
            idx = np.flatnonzero((movie == m) & (run == r))
            seqs.append(idx[np.argsort(start[idx], kind="stable")])
    return seqs


def single_window_sequences(n):
    """Every window as its own sequence of length 1: the no-memory control."""
    return [np.array([i]) for i in range(n)]


def _pad(arrays, seqs):
    """Stack rows of each array into (n_sequences, longest, ...) plus a mask of real steps."""
    L = max(len(s) for s in seqs)
    mask = torch.zeros(len(seqs), L, dtype=torch.bool)
    out = [torch.zeros(len(seqs), L, a.shape[1]) for a in arrays]
    for i, s in enumerate(seqs):
        mask[i, :len(s)] = True
        for o, a in zip(out, arrays):
            o[i, :len(s)] = torch.as_tensor(np.asarray(a[s], np.float32))
    return out, mask


# ------------------------------------------------------------------------------- model

@dataclass(frozen=True)
class GRUConfig:
    hidden: int = 32
    dropout: float = 0.3
    lr: float = 3e-3
    weight_decay: float = 1e-4
    max_epochs: int = 300
    n_components: int = 16


class EmotionGRU(nn.Module):
    """dropout -> one forward-only GRU layer -> dropout -> linear layer to the emotions."""

    def __init__(self, n_in, n_out, hidden=32, dropout=0.3):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):
        h, _ = self.gru(self.drop(x))
        return self.head(self.drop(h))


@dataclass
class Trained:
    model: EmotionGRU
    y_mean: np.ndarray
    y_sd: np.ndarray
    val_curve: np.ndarray = field(default_factory=lambda: np.empty(0))   # per epoch, if validated

    def predict(self, Z, seqs):
        """Predictions for the rows covered by `seqs`, in the original row order of Z."""
        (x,), mask = _pad([Z], seqs)
        self.model.eval()
        with torch.no_grad():
            out = self.model(x).numpy()
        pred = np.full((len(Z), len(self.y_mean)), np.nan)
        for i, s in enumerate(seqs):
            pred[s] = out[i, :len(s)] * self.y_sd + self.y_mean
        return pred


def train_gru(Z, Y, seqs, cfg=GRUConfig(), seed=0, epochs=None, val=None):
    """Train on the rows covered by `seqs`. `val` = (Z, Y, seqs) records a loss per epoch.

    Targets are z-scored per emotion with the training rows, so every emotion counts
    equally in the loss; predictions are converted back to the original scale.
    """
    rows = np.concatenate(seqs)
    Y = np.asarray(Y, np.float64)
    y_mean, y_sd = Y[rows].mean(axis=0), Y[rows].std(axis=0)
    y_sd[y_sd < 1e-8] = 1.0
    torch.manual_seed(seed)
    model = EmotionGRU(Z.shape[1], Y.shape[1], cfg.hidden, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    (x, y), mask = _pad([Z, (Y - y_mean) / y_sd], seqs)
    if val is not None:
        (xv, yv), mask_v = _pad([val[0], (np.asarray(val[1], np.float64) - y_mean) / y_sd], val[2])
    curve = []
    for _ in range(cfg.max_epochs if epochs is None else epochs):
        model.train()
        opt.zero_grad()
        loss = ((model(x) - y)[mask] ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if val is not None:
            model.eval()
            with torch.no_grad():
                curve.append(float(((model(xv) - yv)[mask_v] ** 2).mean()))
    return Trained(model, y_mean, y_sd, np.array(curve))


# -------------------------------------------------------------------------- comparison

def wins_needed(n, level=0.05):
    """Smallest number of wins out of n that a coin flip reaches with probability below `level`."""
    for k in range(n + 1):
        if sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n < level:
            return k
    return n + 1


def compare_per_movie(a, b, level=0.05):
    """Is model A better than model B, given one score per held-out movie (higher = better)?

    The rule, fixed before any result was looked at. A is "better" only if both hold:
    * A scores higher in clearly more than half of the movies: at least `wins_needed`
      of them (a one-sided sign test at `level`), and
    * the bootstrap interval (resampling movies) of the mean difference A - B is above zero.
    "worse" is the mirror image; anything else is "no clear difference".
    """
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    d = d[~np.isnan(d)]
    mean, lo, hi = bootstrap_mean_ci(d, level=1 - level)
    wins, losses, need = int((d > 0).sum()), int((d < 0).sum()), wins_needed(len(d), level)
    verdict = ("better" if wins >= need and lo > 0 else
               "worse" if losses >= need and hi < 0 else "no clear difference")
    return {"n": len(d), "wins": wins, "losses": losses, "needed": need,
            "mean_diff": mean, "low": lo, "high": hi, "verdict": verdict}


# -------------------------------------------------------------------- cross-validation

@dataclass
class SeqCVResult:
    movies: tuple             # held-out movies, in fold order
    pred_gru: np.ndarray      # (N, K) held-out predictions, average over seeds
    pred_gru_seeds: np.ndarray   # (n_seeds, N, K)
    pred_nomem: np.ndarray    # (N, K) same network, one window at a time
    pred_ridge_small: np.ndarray  # (N, K) ridge on the compressed inputs
    epochs: dict              # held-out movie -> {"gru": epochs, "nomem": epochs}
    alpha: dict               # held-out movie -> ridge penalty for the compressed inputs
    n_inputs: int


def _sequence_fold(arrays, task):
    """One held-out movie: choose epochs and penalty on the training movies, then predict it."""
    m, feature_slices, cfg, seeds, alphas, max_inner_folds, torch_threads, solver = task
    X, Y, movie, run, start = (arrays[k] for k in ("X", "Y", "movie", "run", "start"))
    if torch_threads:
        torch.set_num_threads(torch_threads)

    def variants(rows):
        """Sequences for the rows in `rows` (indices into X), as positions within `rows`."""
        return {"gru": run_sequences(movie[rows], run[rows], start[rows]),
                "nomem": single_window_sequences(len(rows))}

    tr_rows, te_rows = np.flatnonzero(movie != m), np.flatnonzero(movie == m)
    # --- choose epochs and penalty by holding out whole training movies
    curves, ridge_mse = {"gru": [], "nomem": []}, []
    for f, (itr, iva) in enumerate(group_folds(movie[tr_rows], max_inner_folds)):
        a_rows, v_rows = tr_rows[itr], tr_rows[iva]
        red = fit_reducer(X[a_rows], feature_slices, cfg.n_components, solver=solver)
        Za, Zv = red.transform(X[a_rows]), red.transform(X[v_rows])
        ridge_mse.append(((ridge_path(Za, Y[a_rows], Zv, alphas) - Y[v_rows]) ** 2).mean(axis=(1, 2)))
        sa, sv = variants(a_rows), variants(v_rows)
        for kind in curves:
            t = train_gru(Za, Y[a_rows], sa[kind], cfg, seed=seeds[0] + f,
                          val=(Zv, Y[v_rows], sv[kind]))
            curves[kind].append(t.val_curve)
    epochs = {k: int(np.argmin(np.mean(c, axis=0))) + 1 for k, c in curves.items()}
    alpha = alphas[int(np.argmin(np.mean(ridge_mse, axis=0)))]
    # --- refit on all training movies, predict the held-out movie
    red = fit_reducer(X[tr_rows], feature_slices, cfg.n_components, solver=solver)
    Ztr, Zte = red.transform(X[tr_rows]), red.transform(X[te_rows])
    small = ridge_path(Ztr, Y[tr_rows], Zte, [alpha])[0]
    s_tr, s_te = variants(tr_rows), variants(te_rows)
    gru = np.stack([train_gru(Ztr, Y[tr_rows], s_tr["gru"], cfg, seed=seed, epochs=epochs["gru"])
                    .predict(Zte, s_te["gru"]) for seed in seeds])
    nomem = [train_gru(Ztr, Y[tr_rows], s_tr["nomem"], cfg, seed=seed, epochs=epochs["nomem"])
             .predict(Zte, s_te["nomem"]) for seed in seeds]
    return {"movie": m, "gru": gru, "nomem": np.mean(nomem, axis=0), "small": small,
            "epochs": epochs, "alpha": alpha, "n_inputs": Ztr.shape[1]}


def lomo_cv_sequence(X, Y, movie, run, start, feature_slices, cfg=GRUConfig(),
                     seeds=(0, 1, 2, 3, 4), alphas=ALPHAS, max_inner_folds=5, progress=None, n_jobs=1,
                     solver=REFERENCE):
    """Leave-one-movie-out predictions of the GRU and its two controls. Rows keep the order of X.

    `n_jobs` held-out movies are computed at the same time (see reelmo.parallel); each
    worker then runs PyTorch on one thread. `progress(movie, epochs, penalty)` is called
    as each movie finishes. `solver` chooses how the compression is computed (see
    reelmo.solvers; default numpy, 64-bit); the networks always train on the CPU.
    """
    movie, run, start = np.asarray(movie), np.asarray(run), np.asarray(start)
    Y = np.asarray(Y, np.float64)
    names = tuple(sorted(set(movie.tolist())))
    if len(names) < 3:
        raise ValueError("need at least 3 movies: 1 held out and 2 to choose epochs and penalty")
    N, K = Y.shape
    pred_seeds = np.full((len(seeds), N, K), np.nan)
    pred_nomem, pred_small = np.full((N, K), np.nan), np.full((N, K), np.nan)
    epochs, alpha, n_inputs = {}, {}, 0
    tasks = [(m, dict(feature_slices), cfg, tuple(seeds), tuple(alphas), max_inner_folds,
              1 if n_jobs > 1 else None, solver) for m in names]
    folds = map_folds(_sequence_fold, tasks, {"X": X, "Y": Y, "movie": movie, "run": run, "start": start},
                      n_jobs, (lambda i, r: progress(r["movie"], r["epochs"], r["alpha"])) if progress else None)
    for r in folds:
        te = movie == r["movie"]
        pred_seeds[:, te], pred_nomem[te], pred_small[te] = r["gru"], r["nomem"], r["small"]
        epochs[r["movie"]], alpha[r["movie"]], n_inputs = r["epochs"], r["alpha"], r["n_inputs"]
    return SeqCVResult(names, pred_seeds.mean(axis=0), pred_seeds, pred_nomem, pred_small,
                       epochs, alpha, n_inputs)
