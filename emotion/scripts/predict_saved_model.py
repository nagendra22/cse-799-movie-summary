#!/usr/bin/env python
"""Emotion curves of a film from its subtitle file, with a saved words-only model. Nothing is trained.

Usage:
    HF_HOME=/home/nagendra/hf HF_HUB_OFFLINE=1 python -I scripts/predict_saved_model.py \
        --saved ../data/models/trained_dialogue/model.npz --name valkaama-2010 \
        --srt data/new_movies/valkaama-2010/Valkaama_Subtitles_en.srt --duration 5586 --out-dir <folder>

The language model, its revision, its layer and its context are read from the saved file; the
language model itself comes from the local Hugging Face cache, and loading fails if the revision
named in the file is not there.
Writes  <out-dir>/predictions.csv (the average, one row per 30 s window) and predictions.npz
(start, speech_fraction, labels, labels_en, language_model, pred, pred_ridge, pred_gru).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np

from reelmo import saved_model
from reelmo.subtitles import parse_srt
from reelmo.text_features import embed_cues, load_language_model


def clock(seconds):
    return f"{int(seconds) // 3600}:{int(seconds) % 3600 // 60:02d}:{int(seconds) % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saved", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--srt", required=True, type=Path)
    ap.add_argument("--duration", required=True, type=float, help="length of the film in seconds")
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()

    t0 = time.time()
    model = saved_model.load(args.saved)
    meta, n_seconds = model.meta, int(args.duration)
    cues = parse_srt(args.srt)
    late = [c for c in cues if c[0] >= n_seconds]
    if not cues or late:
        sys.exit(f"{args.srt}: no cues" if not cues else f"{len(late)} cue(s) start after the end of the film")
    lm, tokenizer = load_language_model(meta["language_model"], revision=meta["language_model_revision"])
    t1 = time.time()
    vectors = embed_cues(lm, tokenizer, [c[2] for c in cues], meta["layer"], meta["context"], meta["step"])
    del lm
    if vectors.shape[1] != meta["n_features"]:
        sys.exit(f"the language model gives {vectors.shape[1]} numbers per cue, the saved model expects {meta['n_features']}")
    t2 = time.time()
    window = meta["window_seconds"]
    starts, X, speech = saved_model.subtitle_windows(cues, vectors, n_seconds, window)
    pred = model.predict(X)
    t3 = time.time()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "predictions.npz", start=starts, speech_fraction=speech,
                        labels=np.array(meta["labels"]), labels_en=np.array(meta["labels_en"]),
                        language_model=np.array(meta["language_model"]),
                        pred=pred["average"], pred_ridge=pred["ridge"], pred_gru=pred["gru"])
    with open(args.out_dir / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start", "end", "start_s", "speech_fraction"] + meta["labels_en"])
        for i, s in enumerate(starts):
            w.writerow([clock(s), clock(s + window), int(s), f"{speech[i]:.2f}"] + [f"{v:.4f}" for v in pred["average"][i]])
    print(f"{args.name}: {len(cues)} cues, {len(starts)} windows of {window} s. Loading the language model "
          f"{t1 - t0:.0f} s, reading the subtitles {t2 - t1:.0f} s, predicting {t3 - t2:.1f} s. "
          f"Wrote {args.out_dir}/predictions.csv and predictions.npz")


if __name__ == "__main__":
    main()
