#!/usr/bin/env python
"""A small GRU over the window sequence, compared with the baselines (leave-one-movie-out).

Usage (after build_windows.py and run_baselines.py):
    python -I scripts/run_gru.py --windows data/processed/windows_w30.npz \
        --baseline-predictions data/processed/baselines_lomo_predictions.npz \
        --out-dir reports --processed-dir data/processed

Writes  <out-dir>/gru_vs_baselines.md, gru_vs_baselines.csv (per movie and emotion),
        <out-dir>/figures/gru_vs_baselines_correlation.png,
        <processed-dir>/gru_lomo_predictions.npz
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
import torch

from reelmo.baselines import bootstrap_mean_ci, circular_shift_p, pearson_columns, rmse_columns
from reelmo.loader import LABELS, LABELS_EN, load_windows
from reelmo.sequence import GRUConfig, compare_per_movie, lomo_cv_sequence
from reelmo.solvers import choose

P_LEVEL = 0.05
BLUE, SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#2a78d6", "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")
MODELS = (("ridge", "Ridge, all features"), ("ridge_small", "Ridge, compressed inputs"),
          ("nomem", "Network without memory"), ("gru", "GRU (memory of earlier windows)"))


def plot(r_ridge, r_gru, order, n_movies, path):
    """One row per emotion: mean correlation of ridge (grey) and the GRU (blue), joined by a line."""
    fig, ax = plt.subplots(figsize=(9, 7.4), facecolor=SURFACE)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.86, bottom=0.11)
    ax.set_facecolor(SURFACE)
    ypos = np.arange(len(order))[::-1]
    ax.axvline(0, color=AXIS, lw=1.2, zorder=1)
    ax.hlines(ypos, r_ridge[order], r_gru[order], color=MUTED, lw=1.4, zorder=2)
    ax.plot(r_ridge[order], ypos, "o", ms=8, mfc=SURFACE, mec=MUTED, mew=1.6, ls="none", zorder=3,
            label="ridge, all features (baseline)")
    ax.plot(r_gru[order], ypos, "o", ms=9, color=BLUE, mec=SURFACE, mew=1.5, ls="none", zorder=4,
            label="GRU")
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
    ax.set_xlabel("Pearson correlation between predicted and actual emotion, per 30 s window,\n"
                  f"mean over the {n_movies} held-out movies (0 = no relationship)", color=INK2, fontsize=9.5)
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK2)
    fig.text(0.03, 0.945, "GRU against the ridge baseline: correlation per emotion on unseen movies",
             fontsize=13, fontweight="bold", color=INK)
    fig.text(0.03, 0.905, f"Leave-one-movie-out over {n_movies} movies. Emotions sorted by the ridge baseline.",
             fontsize=10, color=INK2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def verdict_line(name_a, name_b, c):
    return (f"- **{name_a} vs {name_b}: {c['verdict']}.** Higher in {c['wins']} of {c['n']} movies "
            f"(needs {c['needed']}); mean difference {c['mean_diff']:+.3f} "
            f"(95% interval {c['low']:+.3f} to {c['high']:+.3f}).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, type=Path)
    ap.add_argument("--baseline-predictions", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--processed-dir", required=True, type=Path)
    ap.add_argument("--seeds", type=int, default=5, help="networks trained per held-out movie")
    ap.add_argument("--movies", nargs="*", help="use only these movies (default: all)")
    ap.add_argument("--workers", type=int, default=1,
                    help="held-out movies computed at the same time (each needs a few GB)")
    ap.add_argument("--backend", choices=("numpy", "torch"),
                    help="default torch; numpy is the 64-bit reference")
    ap.add_argument("--precision", choices=("64", "32"), help="default 32 with torch, 64 with numpy")
    ap.add_argument("--device", help="with torch: cpu or cuda (default: cuda if this machine has an NVIDIA GPU)")
    args = ap.parse_args()
    try:
        solver = choose(args.backend, args.precision, args.device)
    except ValueError as e:
        ap.error(str(e))
    print(f"compression computed with: {solver.describe()}", flush=True)
    torch.set_num_threads(4)

    win = load_windows(args.windows)
    keep = np.isin(win.movie, args.movies) if args.movies else np.ones(len(win), bool)
    X, Y, movie, run, start = win.X[keep], win.y[keep].astype(np.float64), win.movie[keep], win.run[keep], win.start[keep]
    with np.load(args.baseline_predictions, allow_pickle=False) as z:
        base = {k: z[k] for k in z.files}
    same = (len(base["movie"]) == len(movie) and np.array_equal(base["movie"], movie)
            and np.array_equal(base["run"], run) and np.array_equal(base["start"], start)
            and np.allclose(base["y"], Y) and tuple(base["labels"]) == tuple(LABELS))
    if not same:
        sys.exit("baseline predictions do not match the windows row by row: re-run scripts/run_baselines.py")

    cfg, seeds = GRUConfig(), tuple(range(args.seeds))
    t0 = time.time()
    res = lomo_cv_sequence(X, Y, movie, run, start, win.feature_slices, cfg, seeds, n_jobs=args.workers, solver=solver,
                           progress=lambda m, e, a: print(
                               f"  {m}: epochs gru {e['gru']}, no-memory {e['nomem']}, "
                               f"ridge penalty {a:g}  [{time.time() - t0:.0f} s]", flush=True))
    movies, K, M = res.movies, len(LABELS), len(res.movies)
    pred = {"mean": base["pred_mean"], "ridge": base["pred_ridge"], "ridge_small": res.pred_ridge_small,
            "nomem": res.pred_nomem, "gru": res.pred_gru}
    assert all(np.isfinite(p).all() for p in pred.values())

    r = {k: np.full((M, K), np.nan) for k in pred if k != "mean"}
    rmse = {k: np.full((M, K), np.nan) for k in pred}
    r_seed = np.full((len(seeds), M, K), np.nan)
    p_gru = np.full((M, K), np.nan)
    n_win = np.zeros(M, int)
    for i, m in enumerate(movies):
        te = movie == m
        n_win[i] = te.sum()
        for k in pred:
            rmse[k][i] = rmse_columns(Y[te], pred[k][te])
            if k != "mean":
                r[k][i] = pearson_columns(Y[te], pred[k][te])
        p_gru[i] = circular_shift_p(Y[te], pred["gru"][te])
        for s in range(len(seeds)):
            r_seed[s, i] = pearson_columns(Y[te], res.pred_gru_seeds[s, te])
    r_movie = {k: np.nanmean(v, axis=1) for k, v in r.items()}        # per movie, mean over emotions
    r_emotion = {k: np.nanmean(v, axis=0) for k, v in r.items()}      # per emotion, mean over movies
    ratio = {k: (rmse[k] ** 2).sum(axis=1) / (rmse["mean"] ** 2).sum(axis=1) for k in r}
    seed_means = np.nanmean(r_seed, axis=2).mean(axis=1)              # one overall mean r per seed
    main_cmp = compare_per_movie(r_movie["gru"], r_movie["ridge"], P_LEVEL)
    mem_cmp = compare_per_movie(r_movie["gru"], r_movie["nomem"], P_LEVEL)
    small_cmp = compare_per_movie(r_movie["ridge_small"], r_movie["ridge"], P_LEVEL)
    err_cmp = compare_per_movie(-ratio["gru"], -ratio["ridge"], P_LEVEL)     # lower error = better
    order = np.argsort(-r_emotion["ridge"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "gru_vs_baselines.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["held_out_movie", "label", "label_en", "n_windows"] + [f"r_{k}" for k in r]
                    + ["p_circular_shift_gru"] + [f"rmse_{k}" for k in rmse] + ["epochs_gru", "epochs_nomem"])
        for i, m in enumerate(movies):
            for j in range(K):
                wr.writerow([m, LABELS[j], LABELS_EN[j], n_win[i]] + [f"{r[k][i, j]:.4f}" for k in r]
                            + [f"{p_gru[i, j]:.4f}"] + [f"{rmse[k][i, j]:.4f}" for k in rmse]
                            + [res.epochs[m]["gru"], res.epochs[m]["nomem"]])
    with open(args.processed_dir / "gru_lomo_predictions.npz", "wb") as f:
        np.savez_compressed(f, y=Y, movie=movie, run=run, start=start, labels=np.array(LABELS),
                            pred_gru=res.pred_gru, pred_gru_seeds=res.pred_gru_seeds,
                            pred_nomem=res.pred_nomem, pred_ridge_small=res.pred_ridge_small)
    plot(r_emotion["ridge"], r_emotion["gru"], order, M, args.out_dir / "figures" / "gru_vs_baselines_correlation.png")

    sig = p_gru < P_LEVEL
    L = []
    L.append("# GRU against the baselines, leave-one-movie-out\n")
    L.append(f"Generated by `scripts/run_gru.py` in {time.time() - t0:.0f} s on CPU. {M} movies, {len(Y)} windows "
             f"of 30 s. Each movie is predicted by models trained on the other {M - 1} movies only. "
             f"Same windows, folds and metrics as `baselines_lomo.md`.\n")
    L.append("## The models\n")
    L.append("- **Predict-the-mean**: the training movies' mean of each emotion (constant, so no correlation).")
    L.append(f"- **Ridge, all features**: the existing baseline on all {X.shape[1]} features.")
    L.append(f"- **Ridge, compressed inputs**: ridge on the {res.n_inputs} compressed inputs the networks get "
             f"({cfg.n_components} principal components each for vgg19, vggish, gpt3 and the power spectrum, "
             f"plus the 5 global visual values; fitted on the training movies only). Shows what the compression costs.")
    L.append("- **Network without memory**: the same network as the GRU, but given one window at a time. "
             "Shows what the network gains without any memory.")
    L.append(f"- **GRU**: one forward-only GRU layer ({cfg.hidden} units) reading the windows of a run in order, "
             f"dropout {cfg.dropout}, then a linear layer to the 20 emotions. The number of training epochs "
             f"(at most {cfg.max_epochs}) is chosen by holding out whole training movies; "
             f"{len(seeds)} networks with different random seeds are averaged.")
    L.append(f"- The compression was computed with: {solver.describe()} (numpy, 64-bit, cpu is the reference "
             f"setting; 32-bit is the default). The networks train on the CPU in every setting.\n")
    L.append("## Verdict\n")
    L.append("Rule fixed before running: A is better than B only if it has the higher mean correlation in "
             "clearly more than half of the held-out movies (one-sided sign test, p < 0.05) **and** the "
             "bootstrap interval of the mean difference across movies excludes zero.\n")
    L.append(verdict_line("GRU", "ridge on all features (the main question)", main_cmp))
    L.append(verdict_line("GRU", "the same network without memory (does memory help?)", mem_cmp))
    L.append(verdict_line("Ridge on compressed inputs", "ridge on all features (what compression costs)", small_cmp))
    L.append(f"- On error (squared error relative to predict-the-mean; lower is better), GRU vs ridge on all "
             f"features: **{err_cmp['verdict']}**; GRU lower in {err_cmp['wins']} of {err_cmp['n']} movies, "
             f"mean difference in the ratio {-err_cmp['mean_diff']:+.3f} "
             f"(95% interval {-err_cmp['high']:+.3f} to {-err_cmp['low']:+.3f}).\n")
    L.append("## Summary\n")
    L.append("| model | mean r | 95% interval across movies | movies with lower squared error than predict-the-mean "
             "| median error ratio | RMSE |")
    L.append("|---|---|---|---|---|---|")
    L.append(f"| Predict-the-mean | n/a | | | 1.00 | {rmse['mean'].mean():.4f} |")
    for k, name in MODELS:
        mean_r, lo, hi = bootstrap_mean_ci(r_movie[k])
        L.append(f"| {name} | {mean_r:+.3f} | {lo:+.3f} to {hi:+.3f} | {int((ratio[k] < 1).sum())} of {M} | "
                 f"{np.median(ratio[k]):.2f} | {rmse[k].mean():.4f} |")
    L.append("\nMean r: correlation per emotion and movie, averaged over the 20 emotions, then over movies. "
             "Error ratio: total squared error divided by that of predict-the-mean (below 1 = better than the mean). "
             "RMSE: average over emotions and movies.\n")
    L.append(f"- GRU seeds: mean r of the {len(seeds)} single networks ranges from {seed_means.min():+.3f} to "
             f"{seed_means.max():+.3f}; averaging their predictions gives {r_movie['gru'].mean():+.3f}.")
    n_tests = int((~np.isnan(p_gru)).sum())
    L.append(f"- GRU emotion-movie pairs above chance (circular-shift test, p < {P_LEVEL}): {int(sig.sum())} of "
             f"{n_tests}; about {n_tests * P_LEVEL:.0f} expected by chance.\n")
    L.append("## Per-emotion correlation (mean over held-out movies)\n")
    L.append("| emotion | label | ridge, all | ridge, compressed | no memory | GRU | GRU - ridge | movies where GRU is higher |")
    L.append("|---|---|---|---|---|---|---|---|")
    for j in order:
        ok = ~np.isnan(r["gru"][:, j]) & ~np.isnan(r["ridge"][:, j])
        L.append(f"| {LABELS_EN[j]} | {LABELS[j]} | " + " | ".join(f"{r_emotion[k][j]:+.2f}" for k, _ in MODELS)
                 + f" | {r_emotion['gru'][j] - r_emotion['ridge'][j]:+.2f} | "
                 f"{int((r['gru'][ok, j] > r['ridge'][ok, j]).sum())} of {int(ok.sum())} |")
    L.append("| **all 20 (mean)** | | " + " | ".join(f"**{r_emotion[k].mean():+.2f}**" for k, _ in MODELS)
             + f" | **{r_emotion['gru'].mean() - r_emotion['ridge'].mean():+.2f}** | |")
    L.append("\n## Per held-out movie\n")
    L.append("| movie | windows | r ridge, all | r ridge, compressed | r no memory | r GRU | GRU - ridge | "
             "error ratio ridge | error ratio GRU | GRU epochs |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for i, m in enumerate(movies):
        L.append(f"| {m} | {n_win[i]} | " + " | ".join(f"{r_movie[k][i]:+.3f}" for k, _ in MODELS)
                 + f" | {r_movie['gru'][i] - r_movie['ridge'][i]:+.3f} | {ratio['ridge'][i]:.2f} | "
                 f"{ratio['gru'][i]:.2f} | {res.epochs[m]['gru']} |")
    text = "\n".join(L) + "\n"
    (args.out_dir / "gru_vs_baselines.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
