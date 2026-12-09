#!/usr/bin/env python
"""Split-half agreement between raters, on the same windows the models are scored on.

For every movie the raters are split into two halves in every possible way; each half's
label is built like the project label and the two halves are correlated per emotion over
the movie's windows (see reelmo.agreement). The labels rebuilt here are checked against
the window file, so the numbers refer to exactly the windows the models use.

Usage:
    python -I scripts/rater_agreement.py --extracted-root data/extracted \
        --windows data/processed/windows_w30.npz --out-dir reports/run_59_movies

Writes  <out-dir>/rater_agreement.csv (one row per movie and emotion).
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np

from reelmo.agreement import ceiling, rater_windows, spearman_brown, split_half
from reelmo.loader import LABELS, LABELS_EN, find_movie_dirs, load_windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted-root", required=True, type=Path)
    ap.add_argument("--windows", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--window", type=int, default=30, help="window length in seconds, as in build_windows.py")
    ap.add_argument("--skip-run-start", type=int, default=30, help="seconds dropped at each run start, as in build_windows.py")
    args = ap.parse_args()

    win = load_windows(args.windows)
    in_file = set(win.movie.tolist())
    rows, r_all = [], []
    for d in find_movie_dirs(args.extracted_root):
        if d.name not in in_file:
            continue
        W = rater_windows(d, args.window, args.skip_run_start)
        saved = win.y[win.movie == d.name]
        if saved.shape != W.shape[1:] or not np.allclose(W.mean(axis=0), saved, atol=1e-5):
            sys.exit(f"{d.name}: the label rebuilt from the raters does not match the window file")
        r, unusable, n_splits = split_half(W)
        r_all.append(r)
        for j in range(len(LABELS)):
            rows.append([d.name, LABELS[j], LABELS_EN[j], W.shape[1], len(W), n_splits,
                         f"{r[j]:.6f}", f"{unusable[j]:.4f}"])
    if len(r_all) != len(in_file):
        sys.exit(f"found raters for {len(r_all)} of the {len(in_file)} movies in the window file")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "rater_agreement.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["movie", "label", "label_en", "n_windows", "n_raters", "n_splits", "r_half", "share_splits_unusable"])
        w.writerows(rows)

    r_all = np.stack(r_all)
    with np.errstate(invalid="ignore"):
        per_movie = lambda a: np.nanmean(a, axis=1).mean()        # mean over emotions, then over movies
        print(f"{len(r_all)} movies; movie-emotion pairs with no usable split: {int(np.isnan(r_all).sum())} of {r_all.size}")
        print(f"mean over emotions, then over movies: halves {per_movie(r_all):+.3f} (measured), "
              f"full groups {per_movie(spearman_brown(r_all)):+.3f} (estimate), "
              f"ceiling for a model {per_movie(ceiling(r_all)):.3f} (estimate)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
