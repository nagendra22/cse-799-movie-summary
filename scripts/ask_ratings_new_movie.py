#!/usr/bin/env python
"""Ask an omni model directly for the emotion ratings of a film that is not in REELMO (no training).

For every 30 s window the model rates the 20 emotions from 0 to 9 (reelmo.zero_shot) twice:
  watching   it gets the picture and the sound of the window, and the dialogue as text
  dialogue   it gets the dialogue as text only (as in the REELMO sanity check)
The film has no viewer ratings, so nothing can be scored. The report sets the two sets of
curves beside the trained words-only curves of predict_new_movie.py for the same windows.

Usage:
    HF_HUB_OFFLINE=1 python -I scripts/ask_ratings_new_movie.py --name valkaama-2010 \
        --film data/new_movies/valkaama-2010/Valkaama_1080p.mkv \
        --srt data/new_movies/valkaama-2010/Valkaama_Subtitles_en.srt \
        --trained data/processed/thor/new_movies/valkaama-2010/predictions.npz \
        --model Qwen/Qwen2.5-Omni-7B --out-dir reports/thor/new_movies/valkaama-2010 \
        --processed-dir data/processed/thor/new_movies/valkaama-2010

The film is decoded once into <processed-dir>/frames_2fps_504x280.rgb and audio_16k_mono.f32
(kept, and reused if present). One line per window is printed as it goes. --limit N asks only
N windows spread over the film and saves nothing (a trial).
Writes  <processed-dir>/asked_ratings.npz
        <out-dir>/asked_ratings.csv, asking_vs_trained.md, asking_curves.png
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for `reelmo`

import numpy as np

from reelmo.clips import clip_inputs, cut, decode_film, open_film
from reelmo.loader import LABELS_EN
from reelmo.subtitles import cue_seconds, parse_srt
from reelmo.text_features import load_language_model
from reelmo.zero_shot import build_question, rate

WINDOW, FPS, WIDTH, HEIGHT = 30, 2, 504, 280
SHOWN = ("agitation", "sadness", "amusement", "tenderness", "compassion")   # as in predict_new_movie.py


def clock(seconds):
    return f"{int(seconds) // 3600}:{int(seconds) % 3600 // 60:02d}:{int(seconds) % 60:02d}"


def top_peaks(values, n=3, apart=4):
    picked = []
    for i in np.argsort(-values):
        if all(abs(int(i) - j) > apart for j in picked):
            picked.append(int(i))
        if len(picked) == n:
            break
    return picked


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--film", required=True, type=Path)
    ap.add_argument("--srt", required=True, type=Path)
    ap.add_argument("--trained", required=True, type=Path, help="predictions.npz of predict_new_movie.py")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--processed-dir", required=True, type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    with np.load(args.trained, allow_pickle=False) as z:
        starts, speech, trained = z["start"], z["speech_fraction"], z["pred"]
        if list(z["labels_en"]) != list(LABELS_EN):
            sys.exit(f"{args.trained}: emotions are not in the usual order")
    n_seconds = int(starts[-1]) + WINDOW
    cues = parse_srt(args.srt)
    earlier, current = [[] for _ in starts], [[] for _ in starts]
    for a, b, text in cues:
        ws = sorted({t // WINDOW for t in cue_seconds(a, b, n_seconds)})
        for w in range(len(starts)):
            if ws and w > ws[-1]:
                earlier[w].append(text)
            elif w in ws:
                current[w].append(text)

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    frames_path = args.processed_dir / f"frames_{FPS}fps_{WIDTH}x{HEIGHT}.rgb"
    audio_path = args.processed_dir / "audio_16k_mono.f32"
    if not (frames_path.exists() and audio_path.exists()):
        print("decoding the film (about 5 minutes)", flush=True)
        decode_film(args.film, frames_path, audio_path, FPS, WIDTH, HEIGHT)
    frames, audio = open_film(frames_path, audio_path, WIDTH, HEIGHT)
    if len(frames) < n_seconds * FPS or len(audio) < (n_seconds - 2) * 16000:
        sys.exit(f"decoded film is too short: {len(frames) / FPS:.0f} s of picture, {len(audio) / 16000:.0f} s of sound")

    import transformers
    model, tokenizer = load_language_model(args.model)
    extractor = transformers.WhisperFeatureExtractor.from_pretrained(args.model, local_files_only=True)
    todo = list(range(len(starts)))
    if args.limit:
        todo = todo[:: max(1, len(todo) // args.limit)][:args.limit]
    watching = np.full((len(starts), len(LABELS_EN)), np.nan)
    dialogue = np.full_like(watching, np.nan)
    print(f"{args.name}: {len(todo)} windows to ask, twice each (watching, dialogue only)", flush=True)
    t0 = time.time()
    for k, i in enumerate(todo):
        t1 = time.time()
        f, a = cut(frames, audio, int(starts[i]), WINDOW, FPS)
        ids, kwargs = clip_inputs(f, a, FPS, extractor, model.config)
        watching[i] = rate(model, tokenizer, build_question(earlier[i], current[i], LABELS_EN, WINDOW, watching=True),
                           LABELS_EN, clip_ids=ids, clip_kwargs=kwargs)
        dialogue[i] = rate(model, tokenizer, build_question(earlier[i], current[i], LABELS_EN, WINDOW), LABELS_EN)
        done, spent = k + 1, time.time() - t0
        print(f"window {done}/{len(todo)}  film time {clock(starts[i])}  took {time.time() - t1:.1f} s  "
              f"elapsed {spent / 60:.1f} min  about {spent / done * (len(todo) - done) / 60:.1f} min left", flush=True)
    if args.limit:
        np.set_printoptions(linewidth=200, suppress=True)
        for i in todo:
            print(f"\n{clock(starts[i])}  {' / '.join(current[i])[:150] or '(no dialogue)'}")
            print("  watching", np.round(watching[i], 1))
            print("  dialogue", np.round(dialogue[i], 1))
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.processed_dir / "asked_ratings.npz", start=starts, speech_fraction=speech,
                        labels_en=np.array(LABELS_EN), watching=watching, dialogue=dialogue)
    with open(args.out_dir / "asked_ratings.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["start", "end", "start_s", "speech_fraction"] + list(LABELS_EN))
        for i, s in enumerate(starts):
            w.writerow([clock(s), clock(s + WINDOW), int(s), f"{speech[i]:.2f}"] + [f"{v:.2f}" for v in watching[i]])

    silent = speech == 0
    r_wt = np.array([corr(watching[:, j], trained[:, j]) for j in range(len(LABELS_EN))])
    r_dt = np.array([corr(dialogue[:, j], trained[:, j]) for j in range(len(LABELS_EN))])
    r_wd = np.array([corr(watching[:, j], dialogue[:, j]) for j in range(len(LABELS_EN))])
    out = [f"# {args.name}: asking {args.model} directly, beside the trained words-only curves", "",
           f"{len(starts)} windows of {WINDOW} s ({int(silent.sum())} without speech), asked in {(time.time() - t0) / 60:.0f} "
           f"minutes. Ratings are from 0 to 9, one emotion at a time (reelmo.zero_shot.rate); nothing is trained. "
           f"Watching = picture ({FPS} frames per second at {WIDTH}x{HEIGHT}), sound and the dialogue as text; "
           f"dialogue = the text only. The film has no viewer ratings, so these numbers say how far the curves "
           f"agree with each other, not which one is right. On 5 REELMO movies the dialogue-only way of asking "
           f"scored +0.09 against viewers and the trained words-only ridge +0.24.", "",
           "## Agreement between the curves (correlation over the windows)", "",
           "| emotion | watching vs trained | dialogue vs trained | watching vs dialogue | watching: mean rating | "
           "watching: range | watching, silent windows: mean |", "|---|---|---|---|---|---|---|"]
    for j in np.argsort(-np.nan_to_num(r_wt, nan=-9)):
        out.append(f"| {LABELS_EN[j]} | {r_wt[j]:+.2f} | {r_dt[j]:+.2f} | {r_wd[j]:+.2f} | {watching[:, j].mean():.1f} "
                   f"| {watching[:, j].min():.1f} to {watching[:, j].max():.1f} | {watching[silent, j].mean():.1f} |")
    out.append(f"| mean | {np.nanmean(r_wt):+.2f} | {np.nanmean(r_dt):+.2f} | {np.nanmean(r_wd):+.2f} | | | |")
    out += ["", "## Highest moments when watching", ""]
    for name in SHOWN:
        j = LABELS_EN.index(name)
        out += [f"### {name}", "", "| time | rating watching | rating dialogue only | trained curve (rank of the window) | dialogue |",
                "|---|---|---|---|---|"]
        rank = (-trained[:, j]).argsort().argsort() + 1
        for i in top_peaks(watching[:, j]):
            said = " / ".join(current[i])
            out.append(f"| {clock(starts[i])} to {clock(starts[i] + WINDOW)} | {watching[i, j]:.1f} | {dialogue[i, j]:.1f} "
                       f"| {trained[i, j]:.3f} ({rank[i]} of {len(starts)}) "
                       f"| {said[:300] + ('...' if len(said) > 300 else '') or '(no dialogue)'} |")
        out.append("")
    (args.out_dir / "asking_vs_trained.md").write_text("\n".join(out))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def z(v):
        return (v - v.mean()) / (v.std() or 1.0)

    fig, axes = plt.subplots(len(SHOWN), 1, figsize=(13, 2.1 * len(SHOWN)), sharex=True)
    minutes = (starts + WINDOW / 2) / 60
    for ax, name in zip(axes, SHOWN):
        j = LABELS_EN.index(name)
        for i in np.flatnonzero(silent):
            ax.axvspan(starts[i] / 60, (starts[i] + WINDOW) / 60, color="0.9", lw=0)
        ax.plot(minutes, z(trained[:, j]), color="C0", lw=1.4, label="trained on REELMO (words only)")
        ax.plot(minutes, z(watching[:, j]), color="C1", lw=1.4, label="asked, watching the clip")
        ax.plot(minutes, z(dialogue[:, j]), color="0.5", lw=0.8, ls="--", label="asked, dialogue only")
        ax.set_ylabel(name)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(ncol=3, frameon=False, loc="upper right", fontsize=8)
    axes[0].set_title(f"{args.name}: three curves per emotion, each scaled to its own mean and spread "
                      f"(grey bands = no speech in the window)", fontsize=10)
    axes[-1].set_xlabel("minutes from the start of the film")
    fig.tight_layout()
    fig.savefig(args.out_dir / "asking_curves.png", dpi=130)
    print(f"wrote {args.out_dir}/asked_ratings.csv, asking_vs_trained.md, asking_curves.png")


if __name__ == "__main__":
    main()
