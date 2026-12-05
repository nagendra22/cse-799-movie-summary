#!/usr/bin/env python
"""Text features of the English subtitles from an open language model, as 30 s windows.

For every movie: the subtitle cues of all runs are read by the model as one dialogue
(reelmo.text_features), each cue gets the mean hidden state of its tokens at one layer,
the cues are placed on the 1 Hz timeline (reelmo.subtitles; zeros where nobody speaks) and
averaged over the same windows as an existing window file. The result is a window file
with one feature block, "text", and the rows, targets and movie names of the reference
file, so run_baselines.py and run_gru.py can read it as they read any window file.

Usage:
    HF_HUB_OFFLINE=1 python -I scripts/build_text_windows.py --extracted-root data/extracted \
        --windows data/processed/windows_w30.npz --model Qwen/Qwen2.5-Omni-7B --layer 20 \
        --context 64 --step 64 --cache-dir data/processed/thor/text/qwen25omni7b_L20_c64 \
        --out data/processed/thor/text/qwen25omni7b_L20_c64/windows_w30.npz

--context: tokens of earlier dialogue every token is read with, at least (fewer at the start
of the movie); with --step S a token can have up to context + S - 1.
The cue vectors of each movie are cached in --cache-dir and reused if present.
"""
import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np

from reelmo.loader import Windows, _run_bounds, find_movie_dirs, load_movie, load_windows, save_windows
from reelmo.subtitles import parse_srt, per_second
from reelmo.text_features import embed_cues, load_language_model


def run_subtitles(movie_dir, language="eng"):
    """{run number: path of its subtitle file}."""
    out = {}
    for p in sorted((Path(movie_dir) / "subtitles").glob(f"*_run-*_subtitles-{language}.srt")):
        out[int(re.search(r"_run-(\d+)_subtitles-", p.name).group(1))] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted-root", required=True, type=Path)
    ap.add_argument("--windows", required=True, type=Path, help="reference window file: rows and targets are taken from it")
    ap.add_argument("--model", required=True, help="name in the local Hugging Face cache")
    ap.add_argument("--layer", required=True, type=int, help="index into the model's hidden states (0 = input embeddings)")
    ap.add_argument("--context", required=True, type=int)
    ap.add_argument("--step", required=True, type=int)
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ref = load_windows(args.windows)
    dirs = {d.name: d for d in find_movie_dirs(args.extracted_root)}
    names = sorted(set(ref.movie.tolist()))
    missing = [m for m in names if m not in dirs]
    if missing:
        sys.exit(f"not extracted: {missing}")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    model = tokenizer = None
    X = None
    print(f"{'movie':42s} cues  seconds with speech  windows without speech")
    for m in names:
        tl = load_movie(dirs[m], features=())
        bounds = _run_bounds(tl.run)
        runs = [int(tl.run[a]) for a, _ in bounds]
        srt = run_subtitles(dirs[m])
        if sorted(srt) != runs:
            sys.exit(f"{m}: subtitle files for runs {sorted(srt)}, ratings for runs {runs}")
        cues = {r: parse_srt(srt[r]) for r in runs}
        texts = [c[2] for r in runs for c in cues[r]]
        cache = args.cache_dir / f"{m}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as z:
                vectors, saved = z["vectors"], z["texts"].tolist()
            if saved != texts:
                sys.exit(f"{cache} was made from different subtitle text; delete it to recompute")
        else:
            if model is None:
                t0 = time.time()
                model, tokenizer = load_language_model(args.model, args.device)
                print(f"loaded {args.model} in {time.time() - t0:.0f} s", flush=True)
            vectors = embed_cues(model, tokenizer, texts, args.layer, args.context, args.step, args.device)
            np.savez(cache, vectors=vectors, texts=np.array(texts),
                     run=np.array([r for r in runs for _ in cues[r]]),
                     start=np.array([c[0] for r in runs for c in cues[r]]),
                     end=np.array([c[1] for r in runs for c in cues[r]]))
        if not np.isfinite(vectors).all():
            sys.exit(f"{m}: non-finite text features")
        timeline, k = [], 0
        for r, (a, b) in zip(runs, bounds):
            timeline.append(per_second(cues[r], vectors[k:k + len(cues[r])], b - a))
            k += len(cues[r])
        timeline = np.concatenate(timeline)
        rows = np.flatnonzero(ref.movie == m)
        if X is None:
            X = np.zeros((len(ref), timeline.shape[1]), np.float32)
        for i in rows:
            X[i] = timeline[ref.start[i]:ref.start[i] + ref.n_seconds[i]].mean(axis=0)
        print(f"{m:42s} {len(texts):4d}  {100 * (np.abs(timeline).sum(axis=1) > 0).mean():5.1f}%"
              f"               {int((np.abs(X[rows]).sum(axis=1) == 0).sum()):3d} of {len(rows)}", flush=True)
    win = Windows(labels=ref.labels, feature_slices={"text": slice(0, X.shape[1])}, X=X, y=ref.y, movie=ref.movie,
                  run=ref.run, start=ref.start, start_in_run=ref.start_in_run, n_seconds=ref.n_seconds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_windows(win, args.out)
    print(f"\n{len(names)} movies, {len(win)} windows, {X.shape[1]} text features -> {args.out}")


if __name__ == "__main__":
    main()
