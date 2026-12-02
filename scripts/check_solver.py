#!/usr/bin/env python
"""Check a ridge solver setting against a saved reference run. Writes nothing.

Runs the ridge baseline on the movies of a saved run with the given setting and prints
the time, the memory of the largest worker, and the three conditions agreed for
"a new setting is fine":
  1. the same ridge penalty is chosen for every held-out movie;
  2. each movie's mean correlation moves by less than 0.001;
  3. no verdict changes (GRU and compressed ridge against ridge, from the saved GRU run).

Usage (30 movies, PyTorch 32-bit on the CPU, 6 workers):
    python -I scripts/check_solver.py --windows data/processed/windows_w30.npz \
        --baseline-predictions data/processed/run_30_movies/baselines_lomo_predictions.npz \
        --gru-predictions data/processed/run_30_movies/gru_lomo_predictions.npz \
        --baseline-csv reports/run_30_movies/baselines_lomo.csv \
        --backend torch --precision 32 --workers 6
"""
import argparse
import csv
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np

from reelmo.baselines import ALPHAS, lomo_cv, pearson_columns
from reelmo.loader import load_windows
from reelmo.sequence import compare_per_movie
from reelmo.solvers import Solver

R_LIMIT = 0.001


def scores(Y, pred, pred_mean, movie, names):
    """Per movie: mean correlation over emotions, and squared error relative to predict-the-mean."""
    r = np.array([np.nanmean(pearson_columns(Y[movie == m], pred[movie == m])) for m in names])
    ratio = np.array([((pred[movie == m] - Y[movie == m]) ** 2).sum()
                      / ((pred_mean[movie == m] - Y[movie == m]) ** 2).sum() for m in names])
    return r, ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, type=Path)
    ap.add_argument("--baseline-predictions", required=True, type=Path, help="saved reference: baselines_lomo_predictions.npz")
    ap.add_argument("--gru-predictions", required=True, type=Path, help="saved reference: gru_lomo_predictions.npz")
    ap.add_argument("--baseline-csv", required=True, type=Path, help="saved reference: baselines_lomo.csv (holds the penalties)")
    ap.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    ap.add_argument("--precision", choices=("64", "32"), default="64")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    try:
        solver = Solver(args.backend, f"float{args.precision}", args.device)
    except ValueError as e:
        ap.error(str(e))

    win = load_windows(args.windows)
    with np.load(args.baseline_predictions, allow_pickle=False) as z:
        base = {k: z[k] for k in z.files}
    with np.load(args.gru_predictions, allow_pickle=False) as z:
        gru = {k: z[k] for k in z.files}
    names = sorted(set(base["movie"].tolist()))
    keep = np.isin(win.movie, names)
    X, Y, movie = win.X[keep], win.y[keep].astype(np.float64), win.movie[keep]
    if not (np.array_equal(movie, base["movie"]) and np.array_equal(win.run[keep], base["run"])
            and np.array_equal(win.start[keep], base["start"]) and np.allclose(Y, base["y"])
            and np.array_equal(movie, gru["movie"]) and np.array_equal(gru["start"], base["start"])):
        sys.exit("the saved predictions do not line up with the window file, row by row")
    saved_alpha = {}
    with open(args.baseline_csv, newline="") as f:
        for row in csv.DictReader(f):
            saved_alpha[row["held_out_movie"]] = float(row["ridge_alpha"])
    if sorted(saved_alpha) != names:
        sys.exit("the CSV and the saved predictions are not for the same movies")
    print(f"{len(names)} movies, {int(keep.sum())} windows; ridge with {solver.describe()}, {args.workers} workers", flush=True)

    t0 = time.time()
    res = lomo_cv(X, Y, movie, ALPHAS, n_jobs=args.workers, solver=solver)
    print(f"time {time.time() - t0:.0f} s")
    if args.workers > 1:
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        print(f"largest worker {peak / (2 ** 30 if sys.platform == 'darwin' else 2 ** 20):.1f} GB")   # bytes on macOS, kB on Linux

    d = np.abs(res.pred_ridge - base["pred_ridge"])
    print(f"predict-the-mean identical: {np.array_equal(res.pred_mean, base['pred_mean'])}")
    print(f"ridge predictions: largest change {d.max():.3g}, mean change {d.mean():.3g}")

    differ = [m for m in names if not np.isclose(res.alpha[m], saved_alpha[m], rtol=1e-4)]
    print(f"condition 1, same penalty: {len(names) - len(differ)} of {len(names)} movies"
          + "".join(f"\n    {m}: saved {saved_alpha[m]:g}, now {res.alpha[m]:g}" for m in differ))

    r_old, ratio_old = scores(Y, base["pred_ridge"], base["pred_mean"], movie, names)
    r_new, ratio_new = scores(Y, res.pred_ridge, base["pred_mean"], movie, names)
    move = np.abs(r_new - r_old)
    print(f"condition 2, per-movie mean correlation: largest move {move.max():.2g} ({names[int(np.argmax(move))]}), "
          f"limit {R_LIMIT}; mean over movies saved {r_old.mean():+.6f}, now {r_new.mean():+.6f}")

    print("condition 3, verdicts (saved -> now):")
    r_gru, ratio_gru = scores(Y, gru["pred_gru"], base["pred_mean"], movie, names)
    r_small, _ = scores(Y, gru["pred_ridge_small"], base["pred_mean"], movie, names)
    unchanged = True
    for label, a, b_old, b_new in (("GRU vs ridge (correlation)", r_gru, r_old, r_new),
                                   ("compressed ridge vs ridge (correlation)", r_small, r_old, r_new),
                                   ("GRU vs ridge (error)", -ratio_gru, -ratio_old, -ratio_new)):
        o, n = compare_per_movie(a, b_old), compare_per_movie(a, b_new)
        unchanged &= o["verdict"] == n["verdict"]
        print(f"    {label}: {o['verdict']} ({o['wins']} of {o['n']}, needs {o['needed']}; {o['mean_diff']:+.4f}, "
              f"{o['low']:+.4f} to {o['high']:+.4f}) -> {n['verdict']} ({n['wins']} of {n['n']}; "
              f"{n['mean_diff']:+.4f}, {n['low']:+.4f} to {n['high']:+.4f})")
    print(f"    ridge beats predict-the-mean on error: saved {int((ratio_old < 1).sum())} of {len(names)}, "
          f"now {int((ratio_new < 1).sum())}")

    ok = not differ and move.max() < R_LIMIT and unchanged
    print("ALL THREE CONDITIONS PASS" if ok else "AT LEAST ONE CONDITION FAILS (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
