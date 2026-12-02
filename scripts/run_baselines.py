#!/usr/bin/env python
"""Predict-the-mean and ridge baselines for emotion, leave-one-movie-out cross-validation.

Usage:
    python -I scripts/build_windows.py --extracted-root data/extracted --out data/processed/windows_w30.npz
    python -I scripts/run_baselines.py --windows data/processed/windows_w30.npz \
        --out-dir reports --processed-dir data/processed [--movies a b c]

Writes  <out-dir>/baselines_lomo.md, baselines_lomo.csv (per movie and emotion),
        <out-dir>/figures/baselines_lomo_correlation.png,
        <processed-dir>/baselines_lomo_predictions.npz
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reelmo.baselines import (ALPHAS, bootstrap_mean_ci, circular_shift_p, lomo_cv,
                              pearson_columns, rmse_columns)
from reelmo.loader import LABELS, LABELS_EN, load_windows
from reelmo.solvers import Solver

P_LEVEL = 0.05
BLUE, SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#2a78d6", "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")


def fmt_r(r):
    return "n/a" if np.isnan(r) else f"{r:+.2f}"


def plot(r, order, path):
    """r: (n_movies, 20). One row per emotion: a grey dot per held-out movie and the mean in blue."""
    n = len(r)
    fig, ax = plt.subplots(figsize=(9, 7.4), facecolor=SURFACE)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.86, bottom=0.12)
    ax.set_facecolor(SURFACE)
    ypos = np.arange(len(order))[::-1]
    ax.axvline(0, color=AXIS, lw=1.2, zorder=1)
    for i in range(n):
        ax.plot(r[i, order], ypos, "o", ms=5, mfc=SURFACE, mec=MUTED, mew=1.1, ls="none", zorder=3,
                label="each held-out movie" if i == 0 else None)
    ax.plot(np.nanmean(r, axis=0)[order], ypos, "o", ms=9, color=BLUE, mec=SURFACE, mew=1.5,
            ls="none", zorder=4, label="mean of the held-out movies")
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{LABELS_EN[j]}  ({LABELS[j].lower()})" for j in order], color=INK, fontsize=9.5)
    ax.set_ylim(-0.8, len(order) - 0.2)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0, labelsize=9)
    ax.set_xlabel("Pearson correlation between predicted and actual emotion, per 30 s window\n"
                  "(0 = no relationship; predict-the-mean has no correlation because it is constant)",
                  color=INK2, fontsize=9.5)
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK2)
    fig.text(0.03, 0.945, "Ridge baseline: correlation per emotion on movies it was not trained on",
             fontsize=13, fontweight="bold", color=INK)
    fig.text(0.03, 0.905, f"Leave-one-movie-out over {n} movies; trained on the other {n - 1}. "
             f"Emotions sorted by mean correlation.", fontsize=10, color=INK2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--processed-dir", required=True, type=Path)
    ap.add_argument("--movies", nargs="*", help="use only these movies (default: all)")
    ap.add_argument("--workers", type=int, default=1,
                    help="held-out movies computed at the same time (same results; each needs several GB)")
    ap.add_argument("--backend", choices=("numpy", "torch"), default="numpy",
                    help="what computes the ridge decomposition (default numpy, the reference)")
    ap.add_argument("--precision", choices=("64", "32"), default="64",
                    help="bits used for the ridge decomposition; 32 needs --backend torch")
    ap.add_argument("--device", default="cpu", help="with --backend torch: cpu, or cuda on a machine with an NVIDIA GPU")
    args = ap.parse_args()
    try:
        solver = Solver(args.backend, f"float{args.precision}", args.device)
    except ValueError as e:
        ap.error(str(e))
    print(f"ridge computed with: {solver.describe()}", flush=True)

    win = load_windows(args.windows)
    keep = np.isin(win.movie, args.movies) if args.movies else np.ones(len(win), bool)
    X, Y, movie, run, start = win.X[keep], win.y[keep].astype(np.float64), win.movie[keep], win.run[keep], win.start[keep]
    t0, done = time.time(), []

    def progress(m, a):
        done.append(m)
        print(f"  {len(done)}/{len(set(movie.tolist()))} {m}: ridge penalty {a:g}  [{time.time() - t0:.0f} s]", flush=True)

    res = lomo_cv(X, Y, movie, ALPHAS, n_jobs=args.workers, progress=progress, solver=solver)
    movies, K, M = res.movies, len(LABELS), len(res.movies)
    print(f"cross-validation over {M} movies took {time.time() - t0:.0f} s", flush=True)

    r, pval, rm_ridge, rm_mean, level = (np.full((M, K), np.nan) for _ in range(5))
    n_win = np.zeros(M, int)
    for i, m in enumerate(movies):
        te = movie == m
        n_win[i] = te.sum()
        r[i] = pearson_columns(Y[te], res.pred_ridge[te])
        assert np.isnan(pearson_columns(Y[te], res.pred_mean[te])).all()   # constant prediction
        pval[i] = circular_shift_p(Y[te], res.pred_ridge[te])
        rm_ridge[i], rm_mean[i] = rmse_columns(Y[te], res.pred_ridge[te]), rmse_columns(Y[te], res.pred_mean[te])
        level[i] = Y[te].mean(axis=0)
    r_emotion = np.nanmean(r, axis=0)                 # per emotion, mean over movies
    r_movie = np.nanmean(r, axis=1)                   # per movie, mean over emotions
    sig = pval < P_LEVEL
    order = np.argsort(-r_emotion)
    mse_ratio = (rm_ridge ** 2).sum(axis=1) / (rm_mean ** 2).sum(axis=1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "baselines_lomo.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["held_out_movie", "label", "label_en", "n_windows", "target_mean", "r_ridge",
                     "p_circular_shift", "r_mean_baseline", "rmse_ridge", "rmse_mean_baseline", "ridge_alpha"])
        for i, m in enumerate(movies):
            for j in range(K):
                wr.writerow([m, LABELS[j], LABELS_EN[j], n_win[i], f"{level[i, j]:.4f}",
                             f"{r[i, j]:.4f}", f"{pval[i, j]:.4f}", "nan", f"{rm_ridge[i, j]:.4f}",
                             f"{rm_mean[i, j]:.4f}", f"{res.alpha[m]:g}"])
    with open(args.processed_dir / "baselines_lomo_predictions.npz", "wb") as f:
        np.savez_compressed(f, y=Y, pred_mean=res.pred_mean, pred_ridge=res.pred_ridge, movie=movie,
                            run=run, start=start, labels=np.array(LABELS))
    plot(r, order, args.out_dir / "figures" / "baselines_lomo_correlation.png")

    mean_r, lo, hi = bootstrap_mean_ci(r_movie)
    n_tests = int((~np.isnan(pval)).sum())
    L = []
    L.append("# Emotion baselines, leave-one-movie-out\n")
    L.append(f"Generated by `scripts/run_baselines.py`. {M} movies, {len(Y)} windows of 30 s, "
             f"{X.shape[1]} features. Each movie is predicted by models trained on the other {M - 1} movies only.\n")
    L.append("- Target: fraction of raters reporting each emotion, averaged over the window "
             "(no pre-smoothing; first 30 s of every run dropped).")
    L.append("- Predict-the-mean: the training movies' mean of each emotion. Its prediction is constant "
             "within a movie, so its correlation is undefined (n/a); RMSE is the fair comparison.")
    L.append("- Ridge: all features z-scored on the training movies; penalty chosen by an inner loop "
             "that holds out whole training movies (at most 5 groups).")
    L.append(f"- Ridge was computed with: {solver.describe()} (numpy, 64-bit, cpu is the reference setting).")
    L.append(f"- Above chance = p < {P_LEVEL} in that movie by a circular-shift test (needed because "
             f"neighbouring windows are similar). With {n_tests} tests, about {n_tests * P_LEVEL:.0f} "
             f"would pass by chance alone.\n")
    L.append("## Summary\n")
    L.append(f"- Mean correlation of ridge over the 20 emotions: **{mean_r:+.3f}** "
             f"(95% interval across movies {lo:+.3f} to {hi:+.3f}; range {r_movie.min():+.3f} to {r_movie.max():+.3f}).")
    L.append(f"- Emotion-movie pairs above chance: {int(sig.sum())} of {n_tests}.")
    L.append(f"- Ridge has lower total squared error than predict-the-mean in "
             f"{int((mse_ratio < 1).sum())} of {M} movies (median ratio {np.median(mse_ratio):.2f}; below 1 = ridge better).")
    L.append(f"- Emotions where ridge has lower RMSE than predict-the-mean (average over movies): "
             f"{int((rm_ridge.mean(axis=0) < rm_mean.mean(axis=0)).sum())} of {K}.\n")
    L.append("## Per-emotion correlation of ridge (held-out movies)\n")
    L.append(f"| emotion | label | mean r | lowest | highest | movies with r > 0 | movies above chance | RMSE ridge | RMSE mean |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for j in order:
        ok = ~np.isnan(r[:, j])
        L.append(f"| {LABELS_EN[j]} | {LABELS[j]} | {fmt_r(r_emotion[j])} | {fmt_r(np.nanmin(r[:, j]))} | "
                 f"{fmt_r(np.nanmax(r[:, j]))} | {int((r[ok, j] > 0).sum())} of {int(ok.sum())} | "
                 f"{int(sig[:, j].sum())} of {int(ok.sum())} | {rm_ridge[:, j].mean():.3f} | {rm_mean[:, j].mean():.3f} |")
    L.append(f"| **all 20 (mean)** | | **{fmt_r(r_emotion.mean())}** | | | | | "
             f"**{rm_ridge.mean():.3f}** | **{rm_mean.mean():.3f}** |")
    L.append("\nRMSE columns are averages over the held-out movies. Predict-the-mean correlation: n/a for every emotion.\n")
    L.append("## Per held-out movie\n")
    L.append("| movie | windows | mean r (20 emotions) | emotions above chance | squared error vs mean | ridge penalty |")
    L.append("|---|---|---|---|---|---|")
    for i, m in enumerate(movies):
        L.append(f"| {m} | {n_win[i]} | {r_movie[i]:+.3f} | {int(sig[i].sum())} of {int((~np.isnan(pval[i])).sum())} | "
                 f"{mse_ratio[i]:.2f} | {res.alpha[m]:g} |")
    L.append("\nSquared error vs mean: total squared error of ridge divided by that of predict-the-mean (below 1 = ridge better).")
    text = "\n".join(L) + "\n"
    (args.out_dir / "baselines_lomo.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
