#!/usr/bin/env python
"""Fit the words-only emotion model once and save it to one file (reelmo.saved_model).

Usage:
    OMP_NUM_THREADS=8 python -I scripts/save_words_model.py \
        --text-windows data/processed/thor/text/qwen25omni7b_L20_c1536/windows_w30.npz \
        --train-movies splits/dev_movies.txt --model Qwen/Qwen2.5-Omni-7B --revision <commit> \
        --layer 20 --context 1536 --step 1536 --out ../data/models/trained_dialogue/model.npz \
        [--check-ridge final_test/text_ridge.npz --check-gru final_test/text_gru.npz]

--model, --revision, --layer, --context and --step describe how the text windows were built;
they are written into the file so that a new film gets the same features.
--check-*: predictions of run_final_test.py for movies of the window file. The saved file is
read back, those movies are predicted with it, and the largest difference is printed.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np
import torch

from reelmo import saved_model
from reelmo.baselines import pearson_columns
from reelmo.loader import LABELS, LABELS_EN, load_windows
from reelmo.sequence import run_sequences
from reelmo.solvers import choose

WINDOW = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-windows", required=True, type=Path)
    ap.add_argument("--train-movies", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True, help="commit of the language model on Hugging Face")
    ap.add_argument("--layer", required=True, type=int)
    ap.add_argument("--context", required=True, type=int)
    ap.add_argument("--step", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--check-ridge", type=Path)
    ap.add_argument("--check-gru", type=Path)
    args = ap.parse_args()
    solver = choose()

    win = load_windows(args.text_windows)
    train = args.train_movies.read_text().split()
    if set(train) - set(win.movie.tolist()) or tuple(win.labels) != tuple(LABELS):
        sys.exit("a training movie is not in the window file, or the labels differ")
    keep = np.isin(win.movie, train)
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = dict(language_model=args.model, language_model_revision=args.revision, layer=args.layer,
                context=args.context, step=args.step, window_seconds=WINDOW, labels=list(LABELS),
                labels_en=list(LABELS_EN), output="fraction of viewers reporting the emotion in the window",
                fitted_with=f"{solver.describe()}; torch {torch.__version__}, numpy {np.__version__}",
                code_commit=commit, training_movies_file=str(args.train_movies))
    t0 = time.time()
    model = saved_model.fit(win.X[keep], win.y[keep].astype(np.float64), win.movie[keep], win.run[keep],
                            win.start[keep], win.feature_slices, meta, solver=solver)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    saved_model.save(model, args.out)
    print(f"fitted on {len(train)} movies ({int(keep.sum())} windows) in {time.time() - t0:.0f} s: ridge penalty "
          f"{model.meta['ridge_penalty']:g}, GRU epochs {model.meta['gru_epochs']}; wrote {args.out} "
          f"({args.out.stat().st_size / 1e6:.1f} MB)")

    if args.check_ridge and args.check_gru:
        model = saved_model.load(args.out)
        with np.load(args.check_ridge) as a, np.load(args.check_gru) as b:
            movie, run, start, Y = a["movie"], a["run"], a["start"], a["y"]
            want = {"ridge": a["pred_ridge"], "gru": b["pred_gru"]}
            want["average"] = (want["ridge"] + want["gru"]) / 2
        rows = np.concatenate([np.flatnonzero((win.movie == m)) for m in dict.fromkeys(movie.tolist())])
        if not (np.array_equal(win.movie[rows], movie) and np.array_equal(win.run[rows], run)
                and np.array_equal(win.start[rows], start)):
            sys.exit("the check files do not line up with the window file")
        got = model.predict(win.X[rows], run_sequences(movie, run, start))
        names = sorted(set(movie.tolist()))
        print(f"check on {len(names)} movies ({len(rows)} windows), the saved file read back:")
        for k in want:
            r = [np.mean([np.nanmean(pearson_columns(Y[movie == m], p[movie == m])) for m in names]) for p in (got[k], want[k])]
            print(f"  {k}: largest difference from the earlier predictions {np.abs(got[k] - want[k]).max():.2e} "
                  f"(predictions range from {want[k].min():.2f} to {want[k].max():.2f}); mean r {r[0]:+.4f}, earlier {r[1]:+.4f}")


if __name__ == "__main__":
    main()
