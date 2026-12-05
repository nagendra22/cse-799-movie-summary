#!/usr/bin/env python
"""Set aside a fixed test set of movies, chosen at random, before any tuning.

The test movies are drawn with a fixed seed from the sorted movie names in the window file,
without looking at any result. The other movies are the working set: every choice of model,
input or setting is made on them (still leave-one-movie-out). The test movies are predicted
once, at the end, by models trained on the working set only.

Usage:
    python -I scripts/make_split.py --windows data/processed/windows_w30.npz --out-dir splits

Writes  <out-dir>/test_movies.txt and <out-dir>/dev_movies.txt (one movie per line).
Refuses to overwrite an existing split: the test set is chosen once.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

SEED = 20261205      # the date the split was made
N_TEST = 15


def split_movies(names, n_test=N_TEST, seed=SEED):
    """(dev, test), both sorted; the same for the same set of names, whatever their order."""
    names = sorted(set(names))
    if not 0 < n_test < len(names):
        raise ValueError(f"cannot set aside {n_test} of {len(names)} movies")
    picked = np.random.default_rng(seed).choice(len(names), size=n_test, replace=False)
    test = sorted(names[i] for i in picked)
    return [m for m in names if m not in set(test)], test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    paths = [args.out_dir / "dev_movies.txt", args.out_dir / "test_movies.txt"]
    if any(p.exists() for p in paths):
        sys.exit(f"a split already exists in {args.out_dir}; it is chosen once and not redrawn")
    with np.load(args.windows, allow_pickle=False) as z:
        names = z["movie"].tolist()
    dev, test = split_movies(names)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path, movies in zip(paths, (dev, test)):
        path.write_text("\n".join(movies) + "\n")
        print(f"wrote {path}: {len(movies)} movies")


if __name__ == "__main__":
    main()
