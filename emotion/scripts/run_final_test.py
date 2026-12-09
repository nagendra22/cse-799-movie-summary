#!/usr/bin/env python
"""Final test: train on the working movies only and predict the test movies. Nothing is scored here.

Each test movie is predicted by the same code as a held-out movie in the cross-validation
(reelmo.final_test), with the other test movies removed, so every model is trained on the
working movies only. Score the saved predictions with scripts/compare_predictions.py.

Usage (ridge and the GRU want different thread settings, see docs/thor.md section 9):
    OMP_NUM_THREADS=7 OPENBLAS_NUM_THREADS=7 python -I scripts/run_final_test.py --part ridge \
        --windows data/processed/thor/windows_w30.npz --dev splits/dev_movies.txt \
        --test splits/test_movies.txt --out data/processed/thor/final_test/all_ridge.npz --workers 2
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I scripts/run_final_test.py --part gru \
        ... --out data/processed/thor/final_test/all_gru.npz --workers 14

Writes --out with the rows of the test movies: y, movie, run, start, labels and
pred_mean + pred_ridge (ridge) or pred_gru + pred_gru_seeds (gru).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np

from reelmo.baselines import ALPHAS
from reelmo.final_test import baseline_test_fold, sequence_test_fold
from reelmo.loader import LABELS, load_windows
from reelmo.parallel import map_folds
from reelmo.sequence import GRUConfig
from reelmo.solvers import choose

SEEDS = (0, 1, 2, 3, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("ridge", "gru"))
    ap.add_argument("--windows", required=True, type=Path)
    ap.add_argument("--dev", required=True, type=Path, help="file with one working movie per line")
    ap.add_argument("--test", required=True, type=Path, help="file with one test movie per line")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    solver = choose()
    print(f"{args.part}, computed with: {solver.describe()}", flush=True)

    win = load_windows(args.windows)
    dev, test = sorted(args.dev.read_text().split()), tuple(sorted(args.test.read_text().split()))
    present = set(win.movie.tolist())
    if set(dev) & set(test) or not set(dev) | set(test) <= present or tuple(win.labels) != tuple(LABELS):
        sys.exit("the two lists overlap, name a movie that is not in the window file, or the labels differ")
    keep = np.isin(win.movie, dev) | np.isin(win.movie, test)
    arrays = {"X": win.X[keep], "Y": win.y[keep].astype(np.float64), "movie": win.movie[keep],
              "run": win.run[keep], "start": win.start[keep]}
    movie = arrays["movie"]
    te = np.isin(movie, test)
    print(f"{len(dev)} working movies ({int((~te).sum())} windows) train; {len(test)} test movies "
          f"({int(te.sum())} windows) are predicted", flush=True)
    t0 = time.time()
    saved = dict(y=arrays["Y"][te], movie=movie[te], run=arrays["run"][te], start=arrays["start"][te],
                 labels=np.array(LABELS))
    N, K = arrays["Y"].shape

    if args.part == "ridge":
        pred_mean, pred_ridge, alphas = np.full((N, K), np.nan), np.full((N, K), np.nan), set()
        folds = map_folds(baseline_test_fold, [(m, test, ALPHAS, solver) for m in test], arrays, args.workers,
                          lambda i, r: print(f"  {r[0]}: ridge penalty {r[2]:g}  [{time.time() - t0:.0f} s]", flush=True))
        for m, mean, alpha, _, pred in folds:
            pred_mean[movie == m], pred_ridge[movie == m] = mean, pred
            alphas.add(float(alpha))
        settings = f"ridge penalty {sorted(alphas)}"
        saved.update(pred_mean=pred_mean[te], pred_ridge=pred_ridge[te])
    else:
        import torch
        torch.set_num_threads(4)
        pred_seeds, epochs = np.full((len(SEEDS), N, K), np.nan), set()
        tasks = [(m, test, dict(win.feature_slices), GRUConfig(), SEEDS, tuple(ALPHAS), 5,
                  1 if args.workers > 1 else None, solver) for m in test]
        folds = map_folds(sequence_test_fold, tasks, arrays, args.workers,
                          lambda i, r: print(f"  {r['movie']}: epochs gru {r['epochs']['gru']}  "
                                             f"[{time.time() - t0:.0f} s]", flush=True))
        for r in folds:
            pred_seeds[:, movie == r["movie"]] = r["gru"]
            epochs.add(r["epochs"]["gru"])
        settings = f"GRU epochs {sorted(epochs)}"
        saved.update(pred_gru=pred_seeds.mean(axis=0)[te], pred_gru_seeds=pred_seeds[:, te])

    # the training movies are the same for every test movie, so the chosen settings must be too
    print(f"{settings} (chosen on the working movies; one value = the same for all test movies)")
    if not all(np.isfinite(v).all() for k, v in saved.items() if k.startswith("pred")):
        sys.exit("some predictions are missing")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **saved)
    print(f"wrote {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
