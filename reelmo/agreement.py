"""Agreement between raters: do two halves of a movie's raters draw the same emotion curve?

The project label is the fraction of a movie's raters who report an emotion
(reelmo.loader). Here the raters are split into two halves, each half's label is built
in the same way on the same windows, and the two are correlated per emotion over the
movie's windows, exactly as a model's prediction is correlated with the label.

Two estimates follow from that measured number (classical test theory; both assume the
raters are interchangeable):

* `spearman_brown`: the agreement expected between the full group and another group of
  the same size (two halves are noisier than two full groups);
* `ceiling`: the correlation a model that knew the shared reaction perfectly would
  reach against the label of one full group.
"""
from __future__ import annotations

import warnings
from itertools import combinations
from pathlib import Path

import numpy as np

from .baselines import pearson_columns
from .loader import AVG, _read_ratings, _run_bounds, _run_files


def rater_windows(movie_dir, window=30, skip_run_start=0):
    """Each rater's own window values for one movie: (raters, windows, 20).

    A value is the share of the window's seconds in which that rater reported the
    emotion (rating > 0). The mean over raters is the project label for the same
    windows (reelmo.loader.make_windows with smooth_width=1 and drop_partial=True).
    """
    emo_root = Path(movie_dir) / "emotion-features"
    raters = {}
    for p in sorted(emo_root.iterdir()) if emo_root.is_dir() else []:
        rf = _run_files(p, "emotion-features") if p.is_dir() and p.name != AVG else {}
        if rf:
            raters[p.name] = rf
    if not raters:
        raise FileNotFoundError(f"no per-rater emotion files under {movie_dir}")
    runs = sorted(next(iter(raters.values())))
    per_rater, run_id = [], None
    for name, rf in raters.items():
        if sorted(rf) != runs:
            raise FileNotFoundError(f"{Path(movie_dir).name}: rater '{name}' has runs {sorted(rf)}, "
                                    f"other raters have runs {runs}")
        parts = [(_read_ratings(rf[r]) > 0).astype(np.float64) for r in runs]
        if run_id is None:
            run_id = np.concatenate([np.full(len(a), r) for r, a in zip(runs, parts)])
        elif sum(len(a) for a in parts) != len(run_id):
            raise ValueError(f"{Path(movie_dir).name}: rater '{name}' has a different number of samples")
        per_rater.append(np.concatenate(parts))
    spans = [(s, s + window) for a, b in _run_bounds(run_id)
             for s in range(a + skip_run_start, b, window) if s + window <= b]
    if not spans:
        raise ValueError(f"{Path(movie_dir).name}: no windows (window={window}, skip_run_start={skip_run_start})")
    return np.stack([np.stack([a[s:e].mean(axis=0) for s, e in spans]) for a in per_rater])


def split_half(W):
    """Correlation between the labels of two halves of the raters, averaged over every split.

    W is (raters, windows, emotions). Every way of dividing the raters into two halves is
    used once (126 ways for 10 raters; with an odd number one half has one rater more).
    Returns (r, unusable, n_splits): per emotion, the mean correlation over the splits where
    it exists, and the share of splits where it does not (an emotion that one half never
    reports is a flat line and has no correlation). r is NaN if no split is usable.
    """
    W = np.asarray(W, np.float64)
    n = len(W)
    if n < 2:
        raise ValueError("need at least 2 raters to split them in two")
    firsts = [c for c in combinations(range(n), n // 2) if n % 2 or 0 in c]
    rs = np.empty((len(firsts), W.shape[2]))
    for i, c in enumerate(firsts):
        rest = [j for j in range(n) if j not in c]
        rs[i] = pearson_columns(W[list(c)].mean(axis=0), W[rest].mean(axis=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN column: stays NaN
        return np.nanmean(rs, axis=0), np.isnan(rs).mean(axis=0), len(firsts)


def spearman_brown(r_half):
    """Agreement expected between two full groups, from the agreement between two halves."""
    r_half = np.asarray(r_half, np.float64)
    return 2 * r_half / (1 + r_half)


def ceiling(r_half):
    """Estimated correlation of a perfect model with the full group's label (0 if agreement is negative)."""
    return np.sqrt(np.clip(spearman_brown(r_half), 0.0, None))
