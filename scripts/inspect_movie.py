#!/usr/bin/env python
"""Inspect one extracted REELMO movie folder. Read-only on the data; no modelling.

Usage:
    python -I scripts/inspect_movie.py \
        --movie-dir data/extracted/<movie>/REELMO/<movie> --out-dir reports

Writes  <out-dir>/inspect_<movie>.txt  and
        <out-dir>/figures/<movie>_group-avg-emotions.png
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
AVG = "subject-avg"

# English glosses are OURS, not part of the dataset (labels are stored in Italian only).
GLOSS = {
    "AMMIRAZIONE": "admiration", "DIVERTIMENTO": "amusement", "ECCITAZIONE": "excitement",
    "GIOIA": "joy", "MERAVIGLIA": "wonder", "SODDISFAZIONE": "satisfaction",
    "SOLLIEVO": "relief", "TENEREZZA": "tenderness", "COMPASSIONE": "compassion",
    "PERPLESSITA": "perplexity", "SORPRESA": "surprise", "AGITAZIONE": "agitation",
    "ANGOSCIA": "anguish", "DELUSIONE": "disappointment", "DISAGIO": "discomfort",
    "DISGUSTO": "disgust", "DISPREZZO": "contempt", "PAURA": "fear", "RABBIA": "anger",
    "TRISTEZZA": "sadness",
}

# Meanings are INFERRED from names, shapes and values; the dataset README does not
# document the HDF5 internals.
MEANING = {
    "Ratings": "emotion ratings, rows = time samples, columns = emotion labels",
    "TaggingCategories": "emotion label for each Ratings column (Italian)",
    "RatingsSamplingFrequency": "sampling rate of Ratings in Hz",
    "Subject": "rater id (or 'subject-avg')",
    "Movie": "movie id",
    "SamplingFrequency": "sampling rate of the feature rows in Hz",
    "fc6": "VGG-19 fc6 activations of movie frames, rows = time, 4096 units",
    "fc1": "VGG-ish first fully connected layer on the audio, rows = time, 4096 units",
    "power": "audio power spectrum, rows = time, columns = frequency bands (looks like dB)",
    "frequency_bands": "centre frequency in Hz of each power column",
    "gpt3": "GPT-3 embedding of the English dialogue, rows = time, 4096 dims",
    "subtitles": "English subtitle text active at each time sample ('' when none)",
    "lightness": "global frame lightness per time sample",
    "contrast": "global frame contrast per time sample",
    "chroma": "global frame chroma per time sample",
    "hue": "global frame hue per time sample (range looks like radians, -pi..pi)",
}

KINDS = [  # (name, glob relative to the movie dir, dataset whose axis 0 is time)
    ("emotion (per rater)", "emotion-features/*/*_emotion-features.h5", "Ratings"),
    ("visual vgg19-fc6", "visual-features/*_vgg19-fc6.h5", "fc6"),
    ("visual global", "visual-features/*_global-visual.h5", "lightness"),
    ("acoustic vggish-fc1", "acoustic-features/*_vggish-fc1.h5", "fc1"),
    ("acoustic power-spectrum", "acoustic-features/*_power-spectrum.h5", "power"),
    ("semantic gpt3", "semantic-features/*_gpt3.h5", "gpt3"),
]


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s)
        self.f.write(s + "\n")


def head(out, title):
    out("")
    out("=" * 78)
    out(title)
    out("=" * 78)


def run_of(path):
    m = re.search(r"_run-(\d+)_", path.name)
    return int(m.group(1)) if m else None


def decode(a):
    """HDF5 string array -> flat list of str."""
    return [x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x) for x in np.ravel(a)]


def file_format(p):
    with open(p, "rb") as f:
        magic = f.read(8)
    if magic == HDF5_MAGIC:
        return "HDF5"
    return {".tsv": "TSV text", ".srt": "SubRip subtitles", ".txt": "plain text",
            "": "plain text"}.get(p.suffix.lower(), "unknown")


def hms(s):
    s = int(round(s))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def parse_hms(t):
    h, m, s = (int(x) for x in t.split(":"))
    return h * 3600 + m * 60 + s


def read_tsv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def srt_span(p):
    """(number of cues, first start s, last end s) of an .srt file."""
    txt = p.read_text(encoding="utf-8", errors="replace")
    ts = re.findall(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", txt)
    if not ts:
        return 0, None, None
    sec = lambda g: int(g[0]) * 3600 + int(g[1]) * 60 + int(g[2]) + int(g[3]) / 1000
    return len(ts), sec(ts[0][:4]), sec(ts[-1][4:])


def describe_h5(out, p):
    with h5py.File(p, "r") as f:
        if len(f.attrs):
            out(f"  file attributes: {dict(f.attrs)}")
        names = []
        f.visititems(lambda n, o: names.append(n))
        for n in names:
            o = f[n]
            if not isinstance(o, h5py.Dataset):
                out(f"  [group] {n}")
                continue
            a = o[()]
            line = f"  {n:<26} shape={str(o.shape):<13} dtype={str(o.dtype):<8}"
            if o.dtype.kind in "fiu":
                nan = int(np.isnan(a).sum()) if a.dtype.kind == "f" else 0
                if a.size == 1:
                    line += f" value={a.ravel()[0]:g}"
                else:
                    line += (f" min={np.nanmin(a):.4g} max={np.nanmax(a):.4g} "
                             f"mean={np.nanmean(a):.4g} NaN={nan}")
            else:
                s = decode(a)
                line += f" e.g. {s[0]!r}" if len(s) == 1 else f" {len(s)} strings"
            out(line)
            out(f"  {'':<26} -> {MEANING.get(n, '(no interpretation)')}")
            if len(o.attrs):
                out(f"  {'':<26} attrs={dict(o.attrs)}")


def load_emotion(p):
    with h5py.File(p, "r") as f:
        return (f["Ratings"][()], decode(f["TaggingCategories"][()]),
                float(f["RatingsSamplingFrequency"][()].ravel()[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movie-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    mdir = args.movie_dir.resolve()
    movie = mdir.name
    root = mdir.parent  # REELMO/ : holds README and the dataset-level TSVs
    (args.out_dir / "figures").mkdir(parents=True, exist_ok=True)
    out = Tee(args.out_dir / f"inspect_{movie}.txt")
    out(f"REELMO inspection report for movie '{movie}'")
    out(f"movie dir: {args.movie_dir}")

    # ------------------------------------------------------------------ 1. files
    head(out, "1. FILE INVENTORY (every file, size, format)")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    by_dir = defaultdict(list)
    for p in files:
        by_dir[p.parent.relative_to(root)].append(p)
    fmt_count = defaultdict(int)
    for d in sorted(by_dir):
        out(f"\n{d if str(d) != '.' else '(dataset root)'}/")
        for p in sorted(by_dir[d]):
            fmt = file_format(p)
            fmt_count[fmt] += 1
            out(f"  {p.stat().st_size:>11,d} B  {fmt:<17} {p.name}")
    out(f"\nTotal files: {len(files)}   by format: {dict(fmt_count)}")

    # ------------------------------------------------------- 2. HDF5 structure
    head(out, "2. HDF5 STRUCTURE (one example file per kind; meanings are inferred)")
    examples = [("emotion (group average)", f"emotion-features/{AVG}/*_emotion-features.h5")]
    examples += [(k, g) for k, g, _ in KINDS]
    for kind, pattern in examples:
        cands = sorted(p for p in mdir.glob(pattern)
                       if kind != "emotion (per rater)" or p.parent.name != AVG)
        if not cands:
            out(f"\n[{kind}] NO FILES MATCH {pattern}")
            continue
        out(f"\n[{kind}] {cands[0].relative_to(mdir)}")
        describe_h5(out, cands[0])

    # --------------------------------- 3. consistency across runs / time length
    head(out, "3. RUNS: samples per run in every modality")
    n_samples = defaultdict(dict)   # kind -> run -> set of time lengths
    fs_seen = defaultdict(set)      # kind -> sampling frequencies
    for kind, pattern, tkey in KINDS:
        layouts = set()
        for p in sorted(mdir.glob(pattern)):
            with h5py.File(p, "r") as f:
                fskey = "RatingsSamplingFrequency" if "Ratings" in f else "SamplingFrequency"
                fs_seen[kind].add(float(f[fskey][()].ravel()[0]))
                n_samples[kind].setdefault(run_of(p), set()).add(f[tkey].shape[0])
                layouts.add(tuple(sorted((n, f[n].shape[1:], str(f[n].dtype)) for n in f
                                         if f[n].shape[0] != f[tkey].shape[0] or n == tkey
                                         or f[n].ndim > 1)))
                bad = [n for n in f if f[n].dtype.kind == "f"
                       and not np.isfinite(f[n][()]).all()]
                if bad:
                    out(f"  NON-FINITE values in {p.relative_to(mdir)}: {bad}")
        if len({tuple((n, s[1:] if n != tkey else s, d) for n, s, d in lay)
                for lay in layouts}) > 1:
            out(f"  NOTE [{kind}]: dataset layout differs between files")

    runs = sorted({r for k in n_samples for r in n_samples[k]})
    mrow = next((r for r in read_tsv(root / "movies.tsv") if r["movie-id"] == movie), None)
    tsv_dur = {r: parse_hms(mrow[f"run-{r:02d}"]) for r in runs} if mrow else {}

    out(f"Runs found in file names: {runs}")
    out("")
    hdr = f"{'modality':<26}" + "".join(f"run-{r:02d}".rjust(9) for r in runs) + "    total   Hz"
    out(hdr)
    out("-" * len(hdr))
    for kind, _, _ in KINDS:
        cells = "".join(("/".join(str(x) for x in sorted(n_samples[kind].get(r, {"-"})))).rjust(9)
                        for r in runs)
        tot = sum(max(n_samples[kind][r]) for r in runs if r in n_samples[kind])
        out(f"{kind:<26}{cells}{tot:>9}   {sorted(fs_seen[kind])}")
    if tsv_dur:
        out(f"{'movies.tsv duration (s)':<26}" + "".join(str(tsv_dur[r]).rjust(9) for r in runs)
            + f"{sum(tsv_dur.values()):>9}")
        out(f"{'movies.tsv duration':<26}" + "".join(hms(tsv_dur[r]).rjust(9) for r in runs)
            + f"{hms(sum(tsv_dur.values())):>9}")
    lens = {r: {max(n_samples[k][r]) for k in n_samples if r in n_samples[k]} for r in runs}
    for r in runs:
        spread = set().union(*(n_samples[k].get(r, set()) for k in n_samples))
        status = "all modalities agree" if len(spread) == 1 else f"MISMATCH {sorted(spread)}"
        extra = f"; samples - movies.tsv seconds = {max(spread) - tsv_dur[r]:+d}" if tsv_dur else ""
        out(f"  run-{r:02d}: {status}{extra}")
    if mrow:
        out(f"\nmovies.tsv row: title={mrow['movie-title']!r} year={mrow['year']} "
            f"length={mrow['length']} min fps={mrow['fps']} tot-runs={mrow['tot-runs']} "
            f"exp-duration={mrow['exp-duration']} notes={mrow['notes']!r}")

    out("\nSubtitles (.srt), timestamps as written in the files:")
    for p in sorted((mdir / "subtitles").glob("*.srt")):
        n, first, last = srt_span(p)
        r = run_of(p)
        out(f"  {p.name:<52} cues={n:<4} first start={first:8.1f}s  last end={last:8.1f}s"
            f"  (run has {max(lens[r])} samples)")

    # ------------------------------------------------------ 4. time resolution
    head(out, "4. TIME RESOLUTION")
    all_fs = sorted(set().union(*fs_seen.values()))
    out(f"Sampling-frequency fields across all HDF5 files: {all_fs} Hz")
    if tsv_dur:
        for kind, _, _ in KINDS:
            rate = [max(n_samples[kind][r]) / tsv_dur[r] for r in runs if r in n_samples[kind]]
            out(f"  {kind:<26} samples / movies.tsv seconds = "
                + ", ".join(f"{x:.4f}" for x in rate))

    # --------------------------------------------------------------- 5. labels
    head(out, "5. EMOTION LABELS")
    emo = {}  # subject -> run -> (ratings, labels)
    for p in sorted(mdir.glob("emotion-features/*/*_emotion-features.h5")):
        R, labels, _ = load_emotion(p)
        emo.setdefault(p.parent.name, {})[run_of(p)] = (R, labels)
    orders = {tuple(l) for s in emo for _, l in emo[s].values()}
    labels = list(emo[AVG][runs[0]][1])
    out(f"Label count: {len(labels)}; distinct column orders across "
        f"{sum(len(v) for v in emo.values())} emotion files: {len(orders)}")
    if len(orders) > 1:
        out("  WARNING: column order differs between files; align by label name.")
    full = {s: np.concatenate([emo[s][r][0][:, [emo[s][r][1].index(l) for l in labels]]
                               for r in runs]) for s in emo}
    avg = full[AVG]
    out(f"\n{'col':>3}  {'label (as stored)':<15} {'English gloss (ours)':<21}"
        f"{'avg mean':>9}{'avg max':>9}{'% time >0':>11}")
    for i, l in enumerate(labels):
        out(f"{i:>3}  {l:<15} {GLOSS.get(l, '?'):<21}{avg[:, i].mean():>9.4f}"
            f"{avg[:, i].max():>9.3f}{100 * (avg[:, i] > 0).mean():>10.1f}%")

    # ----------------------------------------------------- 6. rating semantics
    head(out, "6. RATING SEMANTICS")
    subs = sorted(s for s in emo if s != AVG)
    out(f"Raters with emotion files: {len(subs)}; group-average folder present: {AVG in emo}")
    out(f"\n{'rater':<34}{'min':>5}{'max':>6}{'#uniq':>7}{'% cells>0':>11}"
        f"{'labels on/s':>13}{'% s none':>10}")
    for s in subs:
        X = full[s]
        active = (X > 0).sum(1)
        out(f"{s:<34}{X.min():>5.0f}{X.max():>6.0f}{len(np.unique(X)):>7}"
            f"{100 * (X > 0).mean():>10.2f}%{active.mean():>13.2f}{100 * (active == 0).mean():>9.1f}%")
    allv = np.unique(np.concatenate([np.unique(full[s]) for s in subs]))
    out(f"\nUnique rating values pooled over raters ({len(allv)}): "
        f"{allv[:30]}{' ...' if len(allv) > 30 else ''}")
    out(f"All rater values integer-valued: {bool(np.all(allv == np.round(allv)))}")
    S = np.stack([full[s] for s in subs])  # raters x time x labels
    out(f"\nGroup average: min={avg.min():.4g} max={avg.max():.4g}; "
        f"unique values {len(np.unique(avg))}")
    out(f"How is '{AVG}' derived from the {len(subs)} rater files? max |difference| per hypothesis:")
    smax = S.max(axis=(1, 2), keepdims=True)
    hyp = {
        "mean of raw ratings": S.mean(0),
        "mean of raw ratings / 100": S.mean(0) / 100,
        "fraction of raters with rating > 0": (S > 0).mean(0),
        "mean of ratings / each rater's max": (S / np.where(smax > 0, smax, 1)).mean(0),
    }
    for name, h in hyp.items():
        out(f"  {name:<40} {np.abs(h - avg).max():.6f}")
    is_fraction = np.abs(hyp["fraction of raters with rating > 0"] - avg).max() < 1e-6
    out(f"\nShare of non-zero rater cells at each level: "
        + ", ".join(f"{v:g}: {100 * (S == v).sum() / (S > 0).sum():.1f}%" for v in allv if v > 0))
    out("Start-of-run effect (mean number of labels a rater has switched on, group average):")
    start = 0
    for r in runs:
        n = emo[AVG][r][0].shape[0]
        seg = avg[start:start + n].sum(1)
        out(f"  run-{r:02d}: first 30 s = {seg[:30].mean():.2f}, rest of run = {seg[30:].mean():.2f}, "
            f"last 30 s = {seg[-30:].mean():.2f}")
        start += n
    pw = sorted(mdir.glob("acoustic-features/*_power-spectrum.h5"))
    if pw:
        with h5py.File(pw[0], "r") as f:
            fb = f["frequency_bands"][()].ravel()
        d = np.diff(fb)
        out(f"\nPower-spectrum bands: {len(fb)} from {fb[0]:g} to {fb[-1]:g} Hz, "
            f"spacing min/max = {d.min():g}/{d.max():g} Hz")

    head(out, "7. PARTICIPANTS FOR THIS MOVIE (participants.tsv)")
    prow = read_tsv(mdir / "participants.tsv")
    out("columns: " + ", ".join(prow[0].keys()))
    for r in prow:
        out("  " + "  ".join(f"{k}={v}" for k, v in r.items() if v != ""))
    ids = {r["id"] for r in prow}
    out(f"ids in participants.tsv: {len(ids)}; with emotion files: {len(ids & set(subs))}; "
        f"emotion files without a participants row: {sorted(set(subs) - ids)}")
    out(f"excluded != 'n': {[r['id'] for r in prow if r.get('excluded', 'n') != 'n']}")
    plots = sorted(p.parent.name for p in mdir.glob("plot/*/*_plot-eng.txt"))
    out(f"raters with an English plot summary: {len(plots)}")

    # --------------------------------------------------- 8. semantic alignment
    head(out, "8. SEMANTIC FEATURES vs SUBTITLES (alignment check)")
    for p in sorted(mdir.glob("semantic-features/*_gpt3.h5")):
        r = run_of(p)
        with h5py.File(p, "r") as f:
            E, subs_txt = f["gpt3"][()], decode(f["subtitles"][()])
        has = np.array([t.strip() != "" for t in subs_txt])
        norm = np.linalg.norm(E, axis=1)
        srt = mdir / "subtitles" / f"{movie}_run-{r:02d}_subtitles-eng.srt"
        _, first, last = srt_span(srt) if srt.exists() else (0, None, None)
        idx = np.flatnonzero(has)
        out(f"  run-{r:02d}: {100 * has.mean():.1f}% of samples have subtitle text; "
            f"first/last text at samples {idx[0]}/{idx[-1]} "
            f"(eng .srt first start {first:.1f}s, last end {last:.1f}s)")
        out(f"          embedding L2 norm: with text mean={norm[has].mean():.3f}, "
            f"without text mean={norm[~has].mean():.3f}, "
            f"all-zero rows without text={int((norm[~has] == 0).sum())}/{int((~has).sum())}")

    # ------------------------------------------------------------- 9. figure
    head(out, "9. FIGURE")
    bounds = np.cumsum([emo[AVG][r][0].shape[0] for r in runs])
    fig_path = args.out_dir / "figures" / f"{movie}_group-avg-emotions.png"
    title = mrow["movie-title"] if mrow else movie
    ydesc = ("y = fraction of raters reporting the emotion (rating > 0)" if is_fraction
             else f"y = value stored in the '{AVG}' files")
    plot_curves(avg, labels, bounds, runs, fig_path, title, len(subs), ydesc)
    out(f"Saved {fig_path}  ({avg.shape[0]} samples = {avg.shape[0] / 60:.1f} min; "
        f"run boundaries at samples {bounds[:-1].tolist()})")
    out.f.close()


def plot_curves(avg, labels, bounds, runs, path, title, n_raters, ydesc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
    GRID, AXIS, SERIES = "#e1e0d9", "#c3c2b7", "#2a78d6"
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                         "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED})
    n = len(labels)
    t = np.arange(avg.shape[0]) / 60.0
    ymax = max(0.2, np.ceil(avg.max() * 5) / 5)   # one shared y scale for all panels
    fig, axes = plt.subplots(n, 1, figsize=(12, 0.72 * n + 1.6), sharex=True, sharey=True,
                             facecolor=SURFACE)
    starts = np.concatenate([[0], bounds[:-1]]) / 60.0
    for i, ax in enumerate(axes):
        ax.set_facecolor(SURFACE)
        ax.fill_between(t, avg[:, i], step="mid", color=SERIES, alpha=0.18, linewidth=0)
        ax.plot(t, avg[:, i], color=SERIES, linewidth=1.0, drawstyle="steps-mid")
        for b in bounds[:-1] / 60.0:
            ax.axvline(b, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_ylim(0, ymax)
        ax.set_xlim(0, t[-1])
        ax.set_yticks([0, ymax])
        ax.tick_params(axis="both", length=0, labelsize=7)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.text(-0.045, 0.62, labels[i], transform=ax.transAxes, ha="right", va="center",
                color=INK, fontsize=8.5, fontweight="bold")
        ax.text(-0.045, 0.22, GLOSS.get(labels[i], ""), transform=ax.transAxes, ha="right",
                va="center", color=INK2, fontsize=8)
    for r, s in zip(runs, starts):
        axes[0].text(s + 0.4, ymax * 1.12, f"run {r:02d}", color=INK2, fontsize=8, va="bottom")
    axes[-1].set_xlabel("time from start of run 01, runs concatenated (minutes)", color=INK2)
    axes[-1].set_xticks(np.arange(0, t[-1] + 1, 10))
    fig.suptitle(f"{title}: group-averaged emotion ratings over the full movie",
                 x=0.015, y=0.995, ha="left", va="top", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.015, 0.972,
             f"REELMO '{AVG}' files, {n_raters} raters, 1 sample per second; {ydesc}, same scale "
             f"0 to {ymax:g} in every panel.\nDashed lines mark run boundaries. "
             "English names are our gloss, not part of the dataset.",
             ha="left", va="top", color=INK2, fontsize=9, linespacing=1.5)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.935, bottom=0.035, hspace=0.25)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
