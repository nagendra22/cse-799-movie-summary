#!/usr/bin/env python
"""Picture of the three versions of one emotion target: original, smoothed, 30 s windows.

Usage:
    python -I scripts/plot_target_versions.py \
        --movie-dir data/extracted/<movie>/REELMO/<movie> --out-dir reports/figures \
        [--label AGITAZIONE] [--minutes 10]

Shows a zoomed stretch (the most variable one inside a single run), because an 11 s
smoothing is invisible at full-movie scale.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reelmo.loader import LABELS, LABELS_EN, _run_bounds, load_movie, make_windows, smooth_targets

BLUE, SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#2a78d6", "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")
WINDOW, WIDTH = 30, 11


def pick_stretch(y, run, length):
    """Start of the most variable `length`-second stretch that sits on the window grid of one run."""
    best, best_var = None, -1.0
    for a, b in _run_bounds(run):
        for s in range(a + WINDOW, b - length + 1, WINDOW):
            v = y[s:s + length].var()
            if v > best_var:
                best, best_var = s, v
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--movie-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--label", default="AGITAZIONE", choices=LABELS)
    ap.add_argument("--minutes", type=int, default=10)
    args = ap.parse_args()

    tl = load_movie(args.movie_dir, features=())
    j = LABELS.index(args.label)
    raw = tl.targets[:, j]
    smooth = smooth_targets(tl.targets, tl.run, WIDTH)[:, j]
    win = make_windows(tl, window=WINDOW, smooth_width=WIDTH)

    n = args.minutes * 60
    s = pick_stretch(raw, tl.run, n)
    t = np.arange(s, s + n) / 60                       # minutes into the movie
    raw, smooth = raw[s:s + n], smooth[s:s + n]
    keep = (win.start >= s) & (win.start + WINDOW <= s + n)
    edges = np.r_[win.start[keep], win.start[keep][-1] + WINDOW] / 60
    wvals = win.y[keep, j]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.6), sharex=True, sharey=True, facecolor=SURFACE)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.08, hspace=0.42)

    titles = [
        f"1. Original: one value per second ({n} values shown)",
        f"2. Smoothed: each second replaced by the average of the {WIDTH} seconds around it "
        f"({n} values shown)",
        f"3. Windowed: one average per {WINDOW} seconds ({len(wvals)} values shown)",
    ]
    for k, ax in enumerate(axes):
        ax.set_facecolor(SURFACE)
        if k > 0:   # original as grey context
            ax.plot(t, raw, color=AXIS, lw=1.0, drawstyle="steps-mid", zorder=2)
        if k == 0:
            ax.plot(t, raw, color=BLUE, lw=1.3, drawstyle="steps-mid", zorder=3)
        elif k == 1:
            ax.plot(t, smooth, color=BLUE, lw=2.0, zorder=3)
        else:
            for e in edges:
                ax.axvline(e, color=GRID, lw=0.8, zorder=1)
            ax.stairs(wvals, edges, color=BLUE, lw=2.0, baseline=None, zorder=3)
            ax.plot((edges[:-1] + edges[1:]) / 2, wvals, "o", color=BLUE, ms=5,
                    mec=SURFACE, mew=1.2, zorder=4)
        ax.set_title(titles[k], loc="left", fontsize=11, color=INK, fontweight="bold", pad=6)
        if k > 0:
            ax.text(1.0, 1.04, "grey = original", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=9, color=MUTED)
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks([0, 0.5, 1])
        ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=INK2, length=0, labelsize=9)
    axes[0].set_xlim(t[0], t[-1] + 1 / 60)
    axes[-1].set_xlabel("minutes into the movie", color=INK2, fontsize=10)
    axes[-1].set_xticks(np.arange(np.ceil(t[0]), t[-1] + 0.01, 1))

    en = LABELS_EN[j]
    fig.text(0.07, 0.955, f"{tl.movie}: three versions of the '{en}' ({args.label}) target",
             fontsize=14, fontweight="bold", color=INK)
    fig.text(0.07, 0.915,
             f"y = fraction of the {tl.n_raters} raters reporting the emotion.  "
             f"A {args.minutes}-minute stretch of run {int(tl.run[s])} is shown so the "
             f"differences are visible.", fontsize=10, color=INK2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{tl.movie}_target-versions_{args.label}.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"saved {out}  (seconds {s}..{s + n - 1} of the timeline, {len(wvals)} windows)")


if __name__ == "__main__":
    sys.exit(main())
