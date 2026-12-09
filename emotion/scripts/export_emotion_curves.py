#!/usr/bin/env python
"""Export the emotion curves of a film that is not in REELMO, for the movie summariser.

Writes one JSON file per method (reelmo/export.py describes the format):
    <out-root>/omni_all_inputs_asked/<name>.json   the omni model watching picture, sound and
                                                   words, asked for ratings (0 to 9)
    <out-root>/omni_words_trained/<name>.json      the omni model reading the words, with ridge
                                                   and GRU trained on REELMO viewers (fraction
                                                   of viewers reporting the emotion)
from the files of ask_ratings_new_movie.py and predict_new_movie.py in --processed-dir.

Usage:
    python -I scripts/export_emotion_curves.py --name valkaama-2010 --duration 5585.96 \
        --model Qwen/Qwen2.5-Omni-7B --processed-dir data/processed/thor/new_movies/valkaama-2010 \
        --out-root data/processed/thor/exports/emotion
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np

from reelmo.export import curves_document, write_curves

WINDOW = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--duration", required=True, type=float, help="length of the film in seconds")
    ap.add_argument("--model", required=True, help="the model both methods used")
    ap.add_argument("--processed-dir", required=True, type=Path)
    ap.add_argument("--out-root", required=True, type=Path)
    args = ap.parse_args()
    sources = (("omni_all_inputs_asked", "asked_ratings.npz", "watching", "rating 0-9: how strongly viewers feel the emotion"),
               ("omni_words_trained", "predictions.npz", "pred", "fraction of viewers reporting the emotion (0-1)"))
    for method, file, key, scale in sources:
        with np.load(args.processed_dir / file, allow_pickle=False) as z:
            doc = curves_document(args.name, args.duration, method, args.model, scale,
                                  [str(e) for e in z["labels_en"]], z["start"], WINDOW, z[key])
        out = args.out_root / method / f"{args.name}.json"
        write_curves(out, doc)
        print(f"wrote {out}: {len(doc['windows'])} windows, {len(doc['emotions'])} emotions")


if __name__ == "__main__":
    main()
