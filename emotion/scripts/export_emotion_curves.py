#!/usr/bin/env python
"""Export the emotion curves of a film for the summarization component.

Writes one JSON file per method into --out-dir (reelmo/export.py describes the format):
    trained_dialogue.json   the words-only model trained on REELMO viewers, applied to the film's
                            subtitles (fraction of viewers reporting the emotion); from the
                            predictions.npz of predict_saved_model.py or predict_new_movie.py
    zero_shot.json          the omni model watching picture, sound and words and asked for ratings
                            (0 to 9), nothing trained; from the asked_ratings.npz of
                            ask_ratings_new_movie.py
Give the file of each method you want exported.

Usage:
    python -I scripts/export_emotion_curves.py --name valkaama-2010 --duration 5585.96 \
        --trained-dialogue <folder>/predictions.npz [--model <language model>] \
        [--zero-shot <folder>/asked_ratings.npz] --out-dir ../data/work/valkaama-2010/emotion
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
    ap.add_argument("--model", help="the language model the methods used (default: the one named in the predictions file)")
    ap.add_argument("--trained-dialogue", type=Path, help="predictions.npz of the trained words-only model")
    ap.add_argument("--zero-shot", type=Path, help="asked_ratings.npz of the omni model asked directly")
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    sources = (("trained_dialogue", args.trained_dialogue, "pred", True, "fraction of viewers reporting the emotion (0-1)"),
               ("zero_shot", args.zero_shot, "watching", False, "rating 0-9: how strongly viewers feel the emotion"))
    if not any(file for _, file, *_ in sources):
        ap.error("give --trained-dialogue, --zero-shot or both")
    for method, file, key, trained, scale in sources:
        if file is None:
            continue
        with np.load(file, allow_pickle=False) as z:
            model = args.model or (str(z["language_model"]) if "language_model" in z.files else None)
            if model is None:
                ap.error(f"{file} does not name its language model; give --model")
            doc = curves_document(args.name, args.duration, method, model, scale,
                                  [str(e) for e in z["labels_en"]], z["start"], WINDOW, z[key], trained=trained)
        out = args.out_dir / f"{method}.json"
        write_curves(out, doc)
        print(f"wrote {out}: {len(doc['windows'])} windows, {len(doc['emotions'])} emotions")


if __name__ == "__main__":
    main()
