#!/usr/bin/env python
"""The ridge baseline on one kind of input at a time: picture, sound, words.

picture = vgg19 + global visual, sound = vggish + power spectrum, words = gpt3 (dialogue).
Same windows, same leave-one-movie-out folds and same penalty search as run_baselines.py
(reelmo.baselines.lomo_cv); only the feature columns change. Like run_baselines.py it
computes in 32-bit unless told otherwise (--backend numpy gives the 64-bit reference).
The 59-movie results in reports/run_59_movies/ were computed with numpy in 64-bit, which
took about 1.5 hours with 6 workers on the MacBook.

Usage (after run_baselines.py):
    python -I scripts/run_ridge_by_input.py --windows data/processed/windows_w30.npz \
        --baseline-predictions data/processed/run_59_movies/baselines_lomo_predictions.npz \
        --out-dir reports/run_59_movies --processed-dir data/processed/run_59_movies --workers 6

Writes  <processed-dir>/ridge_by_input_predictions.npz
        <out-dir>/ridge_by_input.csv (one row per movie and emotion; "all" = ridge on all
        inputs and "mean" = predict-the-mean, both from the saved baseline run)
With --reuse-predictions the predictions file is read instead of computed, and only the
CSV is written again.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np

from reelmo.baselines import ALPHAS, lomo_cv, pearson_columns, rmse_columns
from reelmo.loader import LABELS, LABELS_EN, load_windows
from reelmo.solvers import choose

GROUPS = {"picture": ("vgg19", "global"), "sound": ("vggish", "power"), "words": ("gpt3",)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, type=Path)
    ap.add_argument("--baseline-predictions", required=True, type=Path,
                    help="baselines_lomo_predictions.npz of the same movies (ridge on all inputs, predict-the-mean)")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--processed-dir", required=True, type=Path)
    ap.add_argument("--movies", nargs="*", help="use only these movies (default: all)")
    ap.add_argument("--workers", type=int, default=1, help="held-out movies computed at the same time (same results)")
    ap.add_argument("--reuse-predictions", action="store_true", help="read the predictions file instead of computing it")
    ap.add_argument("--backend", choices=("numpy", "torch"),
                    help="default torch; numpy is the 64-bit reference")
    ap.add_argument("--precision", choices=("64", "32"), help="default 32 with torch, 64 with numpy")
    ap.add_argument("--device", help="with torch: cpu or cuda (default: cuda if this machine has an NVIDIA GPU)")
    args = ap.parse_args()
    try:
        solver = choose(args.backend, args.precision, args.device)
    except ValueError as e:
        ap.error(str(e))

    win = load_windows(args.windows)
    keep = np.isin(win.movie, args.movies) if args.movies else np.ones(len(win), bool)
    missing = sorted(set(args.movies or []) - set(win.movie.tolist()))
    if missing:
        ap.error(f"not in the window file: {missing}")
    Y, movie, run, start = win.y[keep].astype(np.float64), win.movie[keep], win.run[keep], win.start[keep]
    names = sorted(set(movie.tolist()))
    pred_path = args.processed_dir / "ridge_by_input_predictions.npz"
    with np.load(args.baseline_predictions, allow_pickle=False) as z:
        base = {k: z[k] for k in ("movie", "run", "start", "y", "pred_mean", "pred_ridge")}
    if not (np.array_equal(base["movie"], movie) and np.array_equal(base["run"], run)
            and np.array_equal(base["start"], start) and np.allclose(base["y"], Y)):
        sys.exit(f"{args.baseline_predictions} does not line up with the window file, row by row")

    if args.reuse_predictions:
        with np.load(pred_path, allow_pickle=False) as z:
            saved = {k: z[k] for k in z.files}
        if not (np.array_equal(saved["movie"], movie) and np.array_equal(saved["run"], run)
                and np.array_equal(saved["start"], start)):
            sys.exit(f"{pred_path} does not line up with the window file, row by row")
        pred = {g: saved[f"pred_{g}"] for g in GROUPS}
        print(f"read {pred_path}")
    else:
        print(f"ridge computed with: {solver.describe()}", flush=True)
        pred = {}
        for g, blocks in GROUPS.items():
            cols = np.concatenate([np.arange(win.X.shape[1])[win.feature_slices[b]] for b in blocks])
            t0 = time.time()
            res = lomo_cv(np.ascontiguousarray(win.X[keep][:, cols]), Y, movie, ALPHAS, n_jobs=args.workers,
                          solver=solver)
            if not np.allclose(res.pred_mean, base["pred_mean"]):
                sys.exit("predict-the-mean differs from the saved baseline run: not the same folds")
            pred[g] = res.pred_ridge
            vals, counts = np.unique(list(res.alpha.values()), return_counts=True)
            print(f"{g}: {len(cols)} columns, {time.time() - t0:.0f} s; penalties chosen "
                  + ", ".join(f"{v:g}: {n} movies" for v, n in zip(vals, counts)), flush=True)
        args.processed_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pred_path, movie=movie, run=run, start=start,
                            **{f"pred_{g}": p for g, p in pred.items()})
        print(f"wrote {pred_path}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "ridge_by_input.csv"
    shown = dict(pred, all=base["pred_ridge"], mean=base["pred_mean"])
    with_r = [g for g in shown if g != "mean"]              # a constant prediction has no correlation
    mean_r = {g: [] for g in with_r}
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["held_out_movie", "label", "label_en", "n_windows"]
                   + [f"r_{g}" for g in with_r] + [f"rmse_{g}" for g in shown])
        for m in names:
            te = movie == m
            r = {g: pearson_columns(Y[te], shown[g][te]) for g in with_r}
            e = {g: rmse_columns(Y[te], shown[g][te]) for g in shown}
            for g in with_r:
                mean_r[g].append(np.nanmean(r[g]))
            for j in range(len(LABELS)):
                w.writerow([m, LABELS[j], LABELS_EN[j], int(te.sum())]
                           + [f"{r[g][j]:.6f}" for g in with_r] + [f"{e[g][j]:.6f}" for g in shown])
    print(f"{len(names)} movies; mean correlation over emotions, then over movies: "
          + ", ".join(f"{g} {np.mean(v):+.4f}" for g, v in mean_r.items()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
