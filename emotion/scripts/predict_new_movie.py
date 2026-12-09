#!/usr/bin/env python
"""Predict the 20 emotion curves of a film that is not in REELMO, from its subtitle file.

The models are the words-only ridge and GRU (and their equal-weight average), trained here
on the movies listed in --train-movies with the text features of build_text_windows.py.
The new film's subtitles are turned into the same features with the same language model
and settings, in 30 s windows from the start of the film. The film is treated exactly like
a held-out movie in the cross-validation (same code, penalty and epochs chosen on the
training movies only); it has no ratings, so nothing can be scored on it.

Usage:
    HF_HUB_OFFLINE=1 python -I scripts/predict_new_movie.py --name valkaama-2010 \
        --srt data/new_movies/valkaama-2010/Valkaama_Subtitles_en.srt --duration 5586 \
        --text-windows data/processed/thor/text/qwen25omni7b_L20_c1536/windows_w30.npz \
        --train-movies splits/dev_movies.txt --model Qwen/Qwen2.5-Omni-7B --layer 20 \
        --context 1536 --step 1536 --out-dir reports/thor/new_movies/valkaama-2010 \
        --processed-dir data/processed/thor/new_movies/valkaama-2010

--model, --layer, --context and --step must be the ones the text windows were built with.
Writes  <processed-dir>/predictions.npz (ridge, each GRU seed, the average)
        <out-dir>/predictions.csv (the average, one row per window), peaks.md, curves.png
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np

from reelmo.baselines import ALPHAS, _baseline_fold
from reelmo.ensemble import average_predictions
from reelmo.loader import LABELS, LABELS_EN, load_windows
from reelmo.sequence import GRUConfig, _sequence_fold
from reelmo.solvers import choose
from reelmo.subtitles import cue_seconds, parse_srt, per_second
from reelmo.text_features import embed_cues, load_language_model

WINDOW = 30
SHOWN = ("agitation", "sadness", "amusement", "tenderness", "compassion")   # best words-only emotions on the working set
SEEDS = (0, 1, 2, 3, 4)


def clock(seconds):
    return f"{int(seconds) // 3600}:{int(seconds) % 3600 // 60:02d}:{int(seconds) % 60:02d}"


def top_peaks(values, n=3, apart=4):
    """Indices of the `n` highest values that are more than `apart` windows from each other."""
    picked = []
    for i in np.argsort(-values):
        if all(abs(int(i) - j) > apart for j in picked):
            picked.append(int(i))
        if len(picked) == n:
            break
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--srt", required=True, type=Path)
    ap.add_argument("--duration", required=True, type=float, help="length of the film in seconds")
    ap.add_argument("--text-windows", required=True, type=Path)
    ap.add_argument("--train-movies", required=True, type=Path, help="file with one training movie per line")
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", required=True, type=int)
    ap.add_argument("--context", required=True, type=int)
    ap.add_argument("--step", required=True, type=int)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--processed-dir", required=True, type=Path)
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for training the GRU")
    args = ap.parse_args()
    solver = choose()

    win = load_windows(args.text_windows)
    train = args.train_movies.read_text().split()
    missing = sorted(set(train) - set(win.movie.tolist()))
    if missing or args.name in win.movie:
        sys.exit(f"not in the window file: {missing}" if missing else f"{args.name} is already a movie in the window file")
    keep = np.isin(win.movie, train)

    # --- the new film: cues -> vectors -> seconds -> windows
    cues = parse_srt(args.srt)
    n_seconds = int(args.duration)
    late = [c for c in cues if c[0] >= n_seconds]
    if not cues or late:
        sys.exit(f"{args.srt}: no cues" if not cues else f"{len(late)} cue(s) start after the end of the film")
    model, tokenizer = load_language_model(args.model)
    vectors = embed_cues(model, tokenizer, [c[2] for c in cues], args.layer, args.context, args.step)
    del model
    timeline = per_second(cues, vectors, n_seconds)
    if timeline.shape[1] != win.X.shape[1]:
        sys.exit(f"the model gives {timeline.shape[1]} numbers per cue, the window file has {win.X.shape[1]}")
    starts = np.arange(0, n_seconds - WINDOW + 1, WINDOW)
    Xn = np.stack([timeline[s:s + WINDOW].mean(axis=0) for s in starts])
    speech = np.array([(np.abs(timeline[s:s + WINDOW]).sum(axis=1) > 0).mean() for s in starts])
    lines = [[] for _ in starts]
    for start, end, text in cues:
        for w in sorted({t // WINDOW for t in cue_seconds(start, end, n_seconds)}):
            if w < len(lines):
                lines[w].append(text)
    print(f"{args.name}: {len(cues)} cues, {len(starts)} windows of {WINDOW} s, "
          f"{int((speech == 0).sum())} without speech", flush=True)

    # --- the film as a held-out movie: same code as the cross-validation; its targets are never read
    X = np.concatenate([win.X[keep], Xn])
    Y = np.concatenate([win.y[keep].astype(np.float64), np.zeros((len(starts), win.y.shape[1]))])
    movie = np.concatenate([win.movie[keep], np.full(len(starts), args.name)])
    run = np.concatenate([win.run[keep], np.ones(len(starts), win.run.dtype)])
    start = np.concatenate([win.start[keep], starts])
    _, _, alpha, _, ridge = _baseline_fold({"X": X, "Y": Y, "movies": movie}, (args.name, ALPHAS, solver))
    print(f"ridge: penalty {alpha:g}", flush=True)
    fold = _sequence_fold({"X": X, "Y": Y, "movie": movie, "run": run, "start": start},
                          (args.name, dict(win.feature_slices), GRUConfig(), SEEDS, tuple(ALPHAS), 5, args.threads, solver))
    print(f"GRU: epochs {fold['epochs']['gru']}, {len(SEEDS)} networks", flush=True)
    gru = fold["gru"].mean(axis=0)
    pred = average_predictions(ridge, gru)

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.processed_dir / "predictions.npz", start=starts, speech_fraction=speech,
                        labels=np.array(LABELS), labels_en=np.array(LABELS_EN), pred=pred, pred_ridge=ridge,
                        pred_gru=gru, pred_gru_seeds=fold["gru"], train_movies=np.array(train))
    with open(args.out_dir / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start", "end", "start_s", "speech_fraction"] + list(LABELS_EN))
        for i, s in enumerate(starts):
            w.writerow([clock(s), clock(s + WINDOW), int(s), f"{speech[i]:.2f}"] + [f"{v:.4f}" for v in pred[i]])

    seed_r = np.mean([np.corrcoef(fold["gru"][a][:, j], fold["gru"][b][:, j])[0, 1]
                      for j in range(len(LABELS)) for a in range(len(SEEDS)) for b in range(a)])
    out = [f"# {args.name}: predicted emotion curves from the subtitles", "",
           f"Words-only ridge + GRU average, trained on {len(train)} REELMO movies ({args.train_movies}). "
           f"Text features: {args.model}, layer {args.layer}, context {args.context} tokens. "
           f"The film has no viewer ratings, so these curves cannot be scored; on held-out REELMO movies "
           f"this model reaches a mean correlation of about +0.23.", "",
           f"- {len(cues)} subtitle cues, {len(starts)} windows of {WINDOW} s, {int((speech == 0).sum())} without any speech "
           f"(there the ridge prediction is the same value every time).",
           f"- Values are the predicted fraction of viewers reporting the emotion in that window.",
           f"- Ridge penalty {alpha:g}; GRU epochs {fold['epochs']['gru']}; mean correlation between the curves of two "
           f"GRU seeds {seed_r:+.2f}; between ridge and the GRU "
           f"{np.mean([np.corrcoef(ridge[:, j], gru[:, j])[0, 1] for j in range(len(LABELS))]):+.2f}.", "",
           "## Range of each curve", "", "| emotion | lowest | mean | highest | REELMO training mean |", "|---|---|---|---|---|"]
    order = np.argsort(-(pred.max(axis=0) - pred.min(axis=0)))
    for j in order:
        out.append(f"| {LABELS_EN[j]} | {pred[:, j].min():.3f} | {pred[:, j].mean():.3f} | {pred[:, j].max():.3f} "
                   f"| {win.y[keep][:, j].mean():.3f} |")
    out += ["", "## Highest moments of the five emotions the words-only model predicts best", ""]
    for name in SHOWN:
        j = LABELS_EN.index(name)
        out += [f"### {name}", "", "| time | predicted | speech in window | dialogue |", "|---|---|---|---|"]
        for i in top_peaks(pred[:, j]):
            said = " / ".join(lines[i])
            out.append(f"| {clock(starts[i])} to {clock(starts[i] + WINDOW)} | {pred[i, j]:.3f} | {100 * speech[i]:.0f}% "
                       f"| {said[:300] + ('...' if len(said) > 300 else '') or '(no dialogue)'} |")
        out.append("")
    (args.out_dir / "peaks.md").write_text("\n".join(out))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(SHOWN), 1, figsize=(13, 2.1 * len(SHOWN)), sharex=True)
    minutes = (starts + WINDOW / 2) / 60
    for ax, name in zip(axes, SHOWN):
        j = LABELS_EN.index(name)
        for i in np.flatnonzero(speech == 0):
            ax.axvspan(starts[i] / 60, (starts[i] + WINDOW) / 60, color="0.9", lw=0)
        ax.plot(minutes, ridge[:, j], color="0.6", lw=0.8, label="ridge")
        ax.plot(minutes, gru[:, j], color="0.6", lw=0.8, ls="--", label="GRU")
        ax.plot(minutes, pred[:, j], color="C0", lw=1.6, label="average")
        ax.set_ylabel(name)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(ncol=3, frameon=False, loc="upper right", fontsize=8)
    axes[0].set_title(f"{args.name}: predicted fraction of viewers reporting each emotion "
                      f"(words only; grey bands = no speech in the window)", fontsize=10)
    axes[-1].set_xlabel("minutes from the start of the film")
    fig.tight_layout()
    fig.savefig(args.out_dir / "curves.png", dpi=130)
    print(f"wrote {args.out_dir}/predictions.csv, peaks.md, curves.png")


if __name__ == "__main__":
    main()
