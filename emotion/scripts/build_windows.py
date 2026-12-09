#!/usr/bin/env python
"""Build the 30 s windows of every extracted movie once and cache them.

Usage:
    python -I scripts/build_windows.py --extracted-root data/extracted \
        --out data/processed/windows_w30.npz

Settings: 30 s windows, no pre-smoothing, first 30 s of every run dropped (blank start).
The model scripts read the cached file, so the HDF5 files are only read here.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np

from reelmo.loader import _run_bounds, concat_windows, find_movie_dirs, load_movie, make_windows, save_windows

WINDOW, SMOOTH, SKIP = 30, 1, 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    parts = []
    print(f"{'movie':24s} runs seconds raters windows")
    for d in find_movie_dirs(args.extracted_root):
        tl = load_movie(d)
        win = make_windows(tl, window=WINDOW, smooth_width=SMOOTH, skip_run_start=SKIP)
        if not (np.isfinite(win.X).all() and np.isfinite(win.y).all()):
            raise ValueError(f"{tl.movie}: non-finite values in the windows")
        print(f"{tl.movie:24s} {len(_run_bounds(tl.run)):4d} {tl.n_seconds:7d} {tl.n_raters:6d} {len(win):7d}",
              flush=True)
        parts.append(win)
    win = concat_windows(parts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_windows(win, args.out)
    print(f"\n{len(parts)} movies, {len(win)} windows, {win.X.shape[1]} features -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
