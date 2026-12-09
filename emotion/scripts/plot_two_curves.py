#!/usr/bin/env python
"""Picture of two sets of emotion curves for a film that is not in REELMO.

Blue: the trained words-only prediction (predict_new_movie.py). Orange: the omni model
asked directly while watching (ask_ratings_new_movie.py). Each curve is scaled to its own
mean and spread; the number in each panel is the correlation between the two.

Usage:
    python -I scripts/plot_two_curves.py --name valkaama-2010 \
        --processed-dir data/processed/thor/new_movies/valkaama-2010 \
        --out-dir reports/thor/new_movies/valkaama-2010
Writes <out-dir>/two_curves.png (five emotions) and two_curves_all_20.png.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WINDOW = 30
SHOWN = ("sadness", "agitation", "amusement", "tenderness", "compassion")


def z(v):
    return (v - v.mean()) / (v.std() or 1.0)


def draw(name, labels, names, starts, silent, trained, watching, path, cols):
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13 if cols == 1 else 18, 2.3 * rows), sharex=True, squeeze=False)
    minutes = (starts + WINDOW / 2) / 60
    for ax, n in zip(axes.T.ravel(), names):
        j = labels.index(n)
        for i in np.flatnonzero(silent):
            ax.axvspan(starts[i] / 60, (starts[i] + WINDOW) / 60, color="0.92", lw=0)
        ax.plot(minutes, z(trained[:, j]), color="#1f77b4", lw=1.5, label="trained on REELMO viewers, reads the words only")
        ax.plot(minutes, z(watching[:, j]), color="#e8710a", lw=1.5,
                label="omni model asked directly, watches picture + sound + words")
        r = np.corrcoef(trained[:, j], watching[:, j])[0, 1]
        ax.set_ylabel(n)
        ax.text(0.005, 0.9, f"agreement {r:+.2f}", transform=ax.transAxes, fontsize=8, color="0.3")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.12), fontsize=9)
    fig.suptitle(f"{name}: two predictions of what viewers feel (each curve scaled to its own mean and spread; "
                 f"grey = no speech)", fontsize=11, y=0.995)
    for ax in axes[-1]:
        ax.set_xlabel("minutes from the start of the film")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--processed-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    with np.load(args.processed_dir / "asked_ratings.npz", allow_pickle=False) as a, \
            np.load(args.processed_dir / "predictions.npz", allow_pickle=False) as t:
        labels, starts, silent = list(a["labels_en"]), a["start"], a["speech_fraction"] == 0
        watching, trained = a["watching"], t["pred"]
        if list(t["labels_en"]) != labels or not np.array_equal(t["start"], starts):
            raise SystemExit("the two files do not hold the same windows and emotions")
    draw(args.name, labels, SHOWN, starts, silent, trained, watching, args.out_dir / "two_curves.png", 1)
    draw(args.name, labels, labels, starts, silent, trained, watching, args.out_dir / "two_curves_all_20.png", 2)
    print(f"wrote {args.out_dir}/two_curves.png, two_curves_all_20.png")


if __name__ == "__main__":
    main()
