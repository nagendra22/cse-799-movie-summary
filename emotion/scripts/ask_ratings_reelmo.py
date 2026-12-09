#!/usr/bin/env python
"""Sanity check: ask a language model directly for emotion ratings of REELMO windows (no training).

For every 30 s window of the chosen movies the model gets the dialogue of the window and
the dialogue before it (reelmo.zero_shot) and rates the 20 emotions from 0 to 10. Its
ratings are scored against the viewers' ratings with the usual measure (correlation per
emotion and movie, averaged over emotions, then movies) and set beside saved held-out
predictions of a trained model on the same windows.

Usage:
    HF_HUB_OFFLINE=1 python -I scripts/ask_ratings_reelmo.py --extracted-root data/extracted \
        --windows data/processed/windows_w30.npz --movies-from splits/dev_movies.txt --n-movies 5 \
        --model Qwen/Qwen2.5-Omni-7B --trained name=file.npz:key [name=file.npz:key ...] \
        --out-dir reports/thor/zero_shot/qwen25omni7b_text --processed-dir data/processed/thor/zero_shot/qwen25omni7b_text

The movies are drawn at random with a fixed seed from --movies-from. --limit N asks only the
first N windows (a trial; nothing is scored or saved).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np

from reelmo.baselines import pearson_columns
from reelmo.loader import LABELS_EN, find_movie_dirs, load_windows
from reelmo.subtitles import cue_seconds, parse_srt
from reelmo.text_features import load_language_model
from reelmo.zero_shot import build_question, rate

SEED = 20261205


def zscore(a):
    sd = a.std(axis=0)
    return (a - a.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted-root", required=True, type=Path)
    ap.add_argument("--windows", required=True, type=Path)
    ap.add_argument("--movies-from", required=True, type=Path)
    ap.add_argument("--n-movies", type=int, default=5)
    ap.add_argument("--model", required=True)
    ap.add_argument("--trained", nargs="*", default=[], metavar="NAME=FILE:KEY")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--processed-dir", required=True, type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    pool = sorted(args.movies_from.read_text().split())
    movies = sorted(pool[i] for i in np.random.default_rng(SEED).choice(len(pool), args.n_movies, replace=False))
    with np.load(args.windows, allow_pickle=False) as z:
        movie, run, start_in_run, n_sec, Y = z["movie"], z["run"], z["start_in_run"], z["n_seconds"], z["y"]
    rows = np.flatnonzero(np.isin(movie, movies))
    dirs = {d.name: d for d in find_movie_dirs(args.extracted_root)}

    questions = []
    for m in movies:
        cues = {}                                  # run -> cues; the film's dialogue in order is runs in order
        for p in sorted((dirs[m] / "subtitles").glob("*_run-*_subtitles-eng.srt")):
            cues[int(p.name.split("_run-")[1][:2])] = parse_srt(p)
        for i in rows[movie[rows] == m]:
            r, a, b = int(run[i]), int(start_in_run[i]), int(start_in_run[i] + n_sec[i])
            earlier = [c[2] for rr in sorted(cues) if rr < r for c in cues[rr]]
            current = []
            for c in cues[r]:
                secs = cue_seconds(c[0], c[1], 10 ** 6)
                if secs.stop <= a:
                    earlier.append(c[2])
                elif secs.start < b:
                    current.append(c[2])
            questions.append(build_question(earlier, current, LABELS_EN, seconds=int(n_sec[i])))
    if args.limit:
        questions = questions[:: max(1, len(questions) // args.limit)][:args.limit]
    print(f"{len(movies)} movies: {', '.join(movies)}; {len(questions)} windows to ask", flush=True)

    model, tokenizer = load_language_model(args.model)
    t0 = time.time()
    ratings = np.stack([rate(model, tokenizer, q, LABELS_EN) for q in questions])
    print(f"asked in {time.time() - t0:.0f} s ({(time.time() - t0) / len(questions):.2f} s per window)", flush=True)
    if args.limit:
        print(questions[len(questions) // 2][-900:])
        print(np.round(ratings, 1))
        return

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.processed_dir / "ratings.npz", rows=rows, movie=movie[rows], ratings=ratings,
                        labels_en=np.array(LABELS_EN))
    filled = ratings
    models = {"asking the model directly (no training)": filled}
    for spec in args.trained:
        name, rest = spec.split("=", 1)
        path, key = rest.rsplit(":", 1)
        with np.load(path, allow_pickle=False) as z:
            sel = np.isin(z["movie"], movies)
            if not np.array_equal(z["movie"][sel], movie[rows]) or not np.allclose(z["y"][sel], Y[rows]):
                sys.exit(f"{path} does not line up with the windows of these movies")
            models[name] = z[key][sel].astype(np.float64)
    first_trained = next((n for n in models if n != "asking the model directly (no training)"), None)

    def per_movie(pred, blend=None):
        out = []
        for m in movies:
            s = movie[rows] == m
            p = zscore(pred[s]) + zscore(blend[s]) if blend is not None else pred[s]
            out.append(np.nanmean(pearson_columns(Y[rows][s].astype(np.float64), p)))
        return np.array(out)

    table = {n: per_movie(p) for n, p in models.items()}
    if first_trained:
        table[f"average of asking and {first_trained} (each scaled within the movie)"] = per_movie(filled, models[first_trained])
    lines = [f"# Asking {args.model} directly for emotion ratings: a sanity check on REELMO", "",
             f"{len(movies)} working movies drawn at random (seed {SEED}), {len(rows)} windows of 30 s. The model gets the "
             f"dialogue only (the window and up to 600 words before it) and rates each emotion from 0 to 9, one emotion at a "
             f"time (reelmo.zero_shot.rate); nothing is trained. The trained models' numbers are their held-out "
             f"predictions for the same windows.", "",
             "| model | mean r | " + " | ".join(movies) + " |", "|---|---|" + "---|" * len(movies)]
    for n, r in table.items():
        lines.append(f"| {n} | {r.mean():+.3f} | " + " | ".join(f"{v:+.3f}" for v in r) + " |")
    Yr = Y[rows].astype(np.float64)
    r_emo = np.nanmean([pearson_columns(Yr[movie[rows] == m], filled[movie[rows] == m]) for m in movies], axis=0)
    lines += ["", "## Asking directly, by emotion", "", "| emotion | mean r over the movies | mean rating | share of windows rated below 0.5 |",
              "|---|---|---|---|"]
    for j in np.argsort(-np.nan_to_num(r_emo, nan=-9)):
        lines.append(f"| {LABELS_EN[j]} | {r_emo[j]:+.2f} | {np.nanmean(ratings[:, j]):.1f} | {np.mean(ratings[:, j] < 0.5):.0%} |")
    text = "\n".join(lines) + "\n"
    (args.out_dir / "sanity_check.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
