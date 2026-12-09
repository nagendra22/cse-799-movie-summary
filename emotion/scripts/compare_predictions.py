#!/usr/bin/env python
"""Compare saved held-out predictions of several models, movie by movie, with the fixed rule.

Nothing is trained. Every model is given as  name=file.npz:key  where the file holds the
arrays movie, run, start and the predictions under `key`, for the same rows in the same
order. Equal-weight averages of models can be added with  --average name=a+b[+c].
Every model is compared with the one named by --versus (reelmo.sequence.compare_per_movie:
sign test across movies and bootstrap interval, on the mean correlation over emotions).

Usage:
    python -I scripts/compare_predictions.py --targets base.npz \
        --pred words_gpt3=by_input.npz:pred_words text=text/base.npz:pred_ridge \
        --versus words_gpt3 [--out report.md]

--targets: a predictions file of run_baselines.py (y and pred_mean are read from it).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np

from reelmo.baselines import bootstrap_mean_ci, pearson_columns
from reelmo.ensemble import average_predictions
from reelmo.sequence import compare_per_movie


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True, type=Path)
    ap.add_argument("--pred", nargs="+", required=True, metavar="NAME=FILE:KEY")
    ap.add_argument("--average", nargs="*", default=[], metavar="NAME=A+B")
    ap.add_argument("--versus", required=True)
    ap.add_argument("--out", type=Path, help="also write the tables to this markdown file")
    args = ap.parse_args()

    with np.load(args.targets, allow_pickle=False) as z:
        Y, movie, run, start, pred_mean = z["y"].astype(np.float64), z["movie"], z["run"], z["start"], z["pred_mean"]
    preds = {}
    for spec in args.pred:
        name, rest = spec.split("=", 1)
        path, key = rest.rsplit(":", 1)
        with np.load(path, allow_pickle=False) as z:
            if not (np.array_equal(z["movie"], movie) and np.array_equal(z["run"], run)
                    and np.array_equal(z["start"], start)):
                sys.exit(f"{path} does not line up with {args.targets}, row by row")
            preds[name] = z[key].astype(np.float64)
    for spec in args.average:
        name, parts = spec.split("=", 1)
        preds[name] = average_predictions(*[preds[p] for p in parts.split("+")])
    if args.versus not in preds:
        sys.exit(f"--versus {args.versus} is not one of {list(preds)}")

    names = sorted(set(movie.tolist()))
    r = {n: np.array([np.nanmean(pearson_columns(Y[movie == m], p[movie == m])) for m in names])
         for n, p in preds.items()}
    sse_mean = np.array([((Y[movie == m] - pred_mean[movie == m]) ** 2).sum() for m in names])
    ratio = {n: np.array([((Y[movie == m] - p[movie == m]) ** 2).sum() for m in names]) / sse_mean
             for n, p in preds.items()}

    lines = [f"{len(names)} movies, {len(Y)} windows. Mean r: correlation per emotion and movie, averaged over "
             f"emotions, then over movies. Error ratio: squared error divided by that of predict-the-mean.", "",
             f"| model | mean r | 95% interval across movies | median error ratio | movies better than predict-the-mean "
             f"| against {args.versus} |", "|---|---|---|---|---|---|"]
    for n in preds:
        mean, lo, hi = bootstrap_mean_ci(r[n])
        if n == args.versus:
            verdict = "-"
        else:
            c = compare_per_movie(r[n], r[args.versus])
            verdict = (f"**{c['verdict']}**: higher in {c['wins']} of {c['n']} (needs {c['needed']}), "
                       f"{c['mean_diff']:+.3f} ({c['low']:+.3f} to {c['high']:+.3f})")
        lines.append(f"| {n} | {mean:+.3f} | {lo:+.3f} to {hi:+.3f} | {np.median(ratio[n]):.2f} "
                     f"| {int((ratio[n] < 1).sum())} of {len(names)} | {verdict} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
