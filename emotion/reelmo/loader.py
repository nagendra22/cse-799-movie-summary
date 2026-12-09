"""REELMO loader: stitch runs, join features to emotion targets, smooth, window.

Assumptions come from DATA_NOTES.md and are checked on load (the loader raises
instead of guessing when a file does not match them):

* every HDF5 file is sampled at 1 Hz and time is axis 0;
* within a run, every modality has the same number of samples.

Targets. The default target is "rater-fraction": the fraction of the movie's raters whose
rating for a label is > 0 at that second, computed here from the per-rater files. The
dataset's own 'subject-avg' files are NOT used by default because they are the same count
divided by the largest count reached anywhere in that movie (9 in two of the three movies
on disk, 10 in the third), so 1.0 means a different number of raters in different movies.
Pass target="subject-avg" to get the files as shipped.

Typical use:

    tl = load_movie("data/extracted/<movie>/REELMO/<movie>")
    win = make_windows(tl)                      # 30 s windows, smoothed targets
    all_win = concat_windows([make_windows(load_movie(d)) for d in find_movie_dirs()])
    # all_win.movie is the group key: split train/val/test by MOVIE only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

# Canonical target column order (the order stored in the files; Italian labels).
LABELS = (
    "AMMIRAZIONE", "DIVERTIMENTO", "ECCITAZIONE", "GIOIA", "MERAVIGLIA",
    "SODDISFAZIONE", "SOLLIEVO", "TENEREZZA", "COMPASSIONE", "PERPLESSITA",
    "SORPRESA", "AGITAZIONE", "ANGOSCIA", "DELUSIONE", "DISAGIO",
    "DISGUSTO", "DISPREZZO", "PAURA", "RABBIA", "TRISTEZZA",
)
# English names from data/raw/README.txt, which lists them in the same order as the columns.
LABELS_EN = (
    "admiration", "amusement", "excitation", "joy", "amazement",
    "contentment", "relief", "tenderness", "compassion", "confusion",
    "surprise", "agitation", "anguish", "disappointment", "embarrassment",
    "disgust", "contempt", "fear", "anger", "sadness",
)

# block name -> (folder, file-name suffix, datasets read in this order)
FEATURE_BLOCKS = {
    "vgg19": ("visual-features", "vgg19-fc6", ("fc6",)),
    "vggish": ("acoustic-features", "vggish-fc1", ("fc1",)),
    "gpt3": ("semantic-features", "gpt3", ("gpt3",)),
    "power": ("acoustic-features", "power-spectrum", ("power",)),
    # hue is an angle, so it is stored as (sin, cos): columns are
    # lightness, contrast, chroma, hue_sin, hue_cos
    "global": ("visual-features", "global-visual", ("lightness", "contrast", "chroma", "hue")),
}
DEFAULT_FEATURES = tuple(FEATURE_BLOCKS)
AVG = "subject-avg"
TARGETS = ("rater-fraction", AVG)


@dataclass
class MovieTimeline:
    """One movie at 1 Hz, runs concatenated in order. Row t is second t of the timeline."""
    movie: str
    labels: tuple          # 20 label names, column order of `targets`
    features: dict         # block name -> (T, d) float32
    targets: np.ndarray    # (T, 20) float32 in [0, 1], unsmoothed
    target: str            # "rater-fraction" or "subject-avg"
    n_raters: int          # number of per-rater folders found for this movie
    run: np.ndarray        # (T,) run number of each second
    t_in_run: np.ndarray   # (T,) seconds since the start of that run

    @property
    def n_seconds(self):
        return len(self.targets)


@dataclass
class Windows:
    """Fixed-length windows. No window spans a run boundary."""
    labels: tuple
    feature_slices: dict   # block name -> slice into the columns of X
    X: np.ndarray          # (N, D) float32, mean of each feature over the window
    y: np.ndarray          # (N, 20) float32, mean of the smoothed targets over the window
    movie: np.ndarray      # (N,) movie id; the group key for by-movie splits
    run: np.ndarray        # (N,) run number
    start: np.ndarray      # (N,) first second of the window on the movie timeline
    start_in_run: np.ndarray  # (N,) first second of the window within its run
    n_seconds: np.ndarray  # (N,) window length (shorter only if drop_partial=False)

    def __len__(self):
        return len(self.y)


def find_movie_dirs(extracted_root="data/extracted"):
    """Movie folders under <root>/<archive>/REELMO/<movie> that have emotion files."""
    return sorted(p.parent for p in Path(extracted_root).glob("*/REELMO/*/emotion-features"))


def _run_files(folder, suffix):
    """{run number: path} for files named ..._run-NN_<suffix>.h5 in `folder`."""
    out = {}
    for p in sorted(Path(folder).glob(f"*_run-*_{suffix}.h5")):
        m = re.search(rf"_run-(\d+)_{re.escape(suffix)}\.h5$", p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def _check_1hz(f, key, path):
    fs = float(np.ravel(f[key][()])[0])
    if fs != 1.0:
        raise ValueError(f"{path}: expected 1 Hz, {key} = {fs}")


def _read_ratings(path):
    """Ratings of one emotion file as (T, 20), columns in LABELS order."""
    with h5py.File(path, "r") as f:
        _check_1hz(f, "RatingsSamplingFrequency", path)
        labels = [x.decode() if isinstance(x, bytes) else str(x)
                  for x in np.ravel(f["TaggingCategories"][()])]
        y = f["Ratings"][()].astype(np.float32, copy=False)
    if sorted(labels) != sorted(LABELS):
        raise ValueError(f"{path}: unexpected emotion labels {labels}")
    if y.ndim != 2 or y.shape[1] != len(LABELS):
        raise ValueError(f"{path}: Ratings has shape {y.shape}, expected (T, {len(LABELS)})")
    return y[:, [labels.index(l) for l in LABELS]]   # reorder columns by name


def _read_block(path, datasets):
    cols = []
    with h5py.File(path, "r") as f:
        _check_1hz(f, "SamplingFrequency", path)
        for name in datasets:
            a = f[name][()].astype(np.float32, copy=False)
            a = a.reshape(len(a), -1)
            cols.append(np.concatenate([np.sin(a), np.cos(a)], axis=1) if name == "hue" else a)
    return cols[0] if len(cols) == 1 else np.concatenate(cols, axis=1)


def _run_targets(movie, r, paths, target):
    """Targets of one run: the subject-avg file as is, or the fraction of raters with rating > 0."""
    if target == AVG:
        return _read_ratings(paths[AVG])
    on = None
    for name, p in paths.items():
        a = _read_ratings(p) > 0          # 50 and 100 both count as "reported"
        if on is None:
            on = a.astype(np.float32)
        elif a.shape != on.shape:
            raise ValueError(f"{movie} run {r}: rater '{name}' has {len(a)} samples, "
                             f"other raters have {len(on)}")
        else:
            on += a
    return on / np.float32(len(paths))


def load_movie(movie_dir, features=DEFAULT_FEATURES, target="rater-fraction"):
    """Stitch all runs of one movie into a single 1 Hz timeline with features and targets.

    target: "rater-fraction" (default, comparable across movies) or "subject-avg"
    (the dataset's file, scaled per movie). See the module docstring.
    """
    movie_dir = Path(movie_dir)
    movie = movie_dir.name
    unknown = [b for b in features if b not in FEATURE_BLOCKS]
    if unknown:
        raise ValueError(f"unknown feature blocks {unknown}; choose from {list(FEATURE_BLOCKS)}")
    if target not in TARGETS:
        raise ValueError(f"unknown target '{target}'; choose from {list(TARGETS)}")

    emo_root = movie_dir / "emotion-features"
    raters = {}
    for p in sorted(emo_root.iterdir()) if emo_root.is_dir() else []:
        rf = _run_files(p, "emotion-features") if p.is_dir() and p.name != AVG else {}
        if rf:
            raters[p.name] = rf
    sources = {AVG: _run_files(emo_root / AVG, "emotion-features")} if target == AVG else raters
    if not sources or not all(sources.values()):
        raise FileNotFoundError(f"no emotion files for target '{target}' under {movie_dir}")
    runs = sorted(next(iter(sources.values())))
    for name, rf in sources.items():
        if sorted(rf) != runs:
            raise FileNotFoundError(
                f"{movie}: rater '{name}' has runs {sorted(rf)}, other raters have runs {runs}")
    files = {b: _run_files(movie_dir / FEATURE_BLOCKS[b][0], FEATURE_BLOCKS[b][1])
             for b in features}
    for b in features:
        if sorted(files[b]) != runs:
            raise FileNotFoundError(
                f"{movie}: feature '{b}' has runs {sorted(files[b])}, targets have runs {runs}")

    ys, run_ids, t_in_run = [], [], []
    xs = {b: [] for b in features}
    for r in runs:
        y = _run_targets(movie, r, {name: rf[r] for name, rf in sources.items()}, target)
        for b in features:
            x = _read_block(files[b][r], FEATURE_BLOCKS[b][2])
            if len(x) != len(y):
                raise ValueError(f"{movie} run {r}: feature '{b}' has {len(x)} samples, "
                                 f"targets have {len(y)}")
            xs[b].append(x)
        ys.append(y)
        run_ids.append(np.full(len(y), r, dtype=np.int16))
        t_in_run.append(np.arange(len(y), dtype=np.int32))
    return MovieTimeline(
        movie=movie, labels=LABELS,
        features={b: np.concatenate(xs[b]) for b in features},
        targets=np.concatenate(ys), target=target, n_raters=len(raters),
        run=np.concatenate(run_ids), t_in_run=np.concatenate(t_in_run))


def _run_bounds(run):
    """[(start, stop), ...] of each contiguous run on the timeline."""
    edges = np.flatnonzero(np.diff(run)) + 1
    return list(zip(np.r_[0, edges].tolist(), np.r_[edges, len(run)].tolist()))


def smooth_targets(targets, run, width=11):
    """Centred moving average over `width` seconds (odd), computed inside each run.

    Nothing is averaged across a run boundary, because ratings restart from blank at
    the start of every run. Near the ends of a run the mean is taken over the seconds
    that exist, so there is no padding. width=1 returns the targets unchanged.
    """
    if width < 1 or width % 2 == 0:
        raise ValueError(f"width must be a positive odd number of seconds, got {width}")
    out = np.empty(targets.shape, dtype=np.float32)
    half = width // 2
    for a, b in _run_bounds(run):
        seg = targets[a:b].astype(np.float64)
        csum = np.concatenate([np.zeros((1, seg.shape[1])), np.cumsum(seg, axis=0)])
        i = np.arange(b - a)
        lo, hi = np.maximum(i - half, 0), np.minimum(i + half + 1, b - a)
        out[a:b] = (csum[hi] - csum[lo]) / (hi - lo)[:, None]
    return out


def make_windows(tl, window=30, smooth_width=11, skip_run_start=0, drop_partial=True):
    """Group seconds into non-overlapping windows of `window` seconds within each run.

    Features are averaged over the window; targets are smoothed (see smooth_targets)
    and then averaged. `skip_run_start` drops that many seconds at the start of every
    run (the blank-start period). The leftover seconds at the end of a run are dropped
    unless drop_partial=False.

    A few files contain NaN seconds (see DATA_NOTES.md). They are harmless when they fall
    in dropped seconds; if one falls inside a window this raises instead of returning NaN.
    """
    if window < 1 or skip_run_start < 0:
        raise ValueError("window must be >= 1 and skip_run_start >= 0")
    y_smooth = smooth_targets(tl.targets, tl.run, smooth_width)
    spans = []
    for a, b in _run_bounds(tl.run):
        for s in range(a + skip_run_start, b, window):
            e = min(s + window, b)
            if e - s == window or not drop_partial:
                spans.append((s, e))
    if not spans:
        raise ValueError(f"{tl.movie}: no windows (window={window}, skip_run_start={skip_run_start})")

    def agg(a):
        return np.stack([a[s:e].mean(axis=0) for s, e in spans]).astype(np.float32)

    blocks, slices, col = [], {}, 0
    for name, x in tl.features.items():
        blocks.append(agg(x))
        bad = ~np.isfinite(blocks[-1]).all(axis=1)
        if bad.any():
            raise ValueError(f"{tl.movie}: non-finite '{name}' features inside {int(bad.sum())} "
                             f"window(s), first starting at second {spans[int(np.argmax(bad))][0]}")
        slices[name] = slice(col, col + x.shape[1])
        col += x.shape[1]
    start = np.array([s for s, _ in spans])
    return Windows(
        labels=tl.labels, feature_slices=slices,
        X=np.concatenate(blocks, axis=1) if blocks else np.empty((len(spans), 0), np.float32),
        y=agg(y_smooth),
        movie=np.full(len(spans), tl.movie), run=tl.run[start],
        start=start, start_in_run=tl.t_in_run[start],
        n_seconds=np.array([e - s for s, e in spans]))


def concat_windows(parts):
    """Stack the windows of several movies; `.movie` identifies the source of each row."""
    first = parts[0]
    for p in parts[1:]:
        if p.labels != first.labels or p.feature_slices != first.feature_slices:
            raise ValueError("cannot concatenate windows with different labels or feature layout")
    cat = lambda name: np.concatenate([getattr(p, name) for p in parts])
    return Windows(labels=first.labels, feature_slices=first.feature_slices,
                   **{n: cat(n) for n in _WINDOW_ARRAYS})


_WINDOW_ARRAYS = ("X", "y", "movie", "run", "start", "start_in_run", "n_seconds")


def save_windows(win, path):
    """Write windows to one .npz file (derived data: keep it under data/processed/)."""
    names = list(win.feature_slices)
    with open(path, "wb") as f:
        np.savez(f, labels=np.array(win.labels), block_names=np.array(names),
                 block_starts=np.array([win.feature_slices[n].start for n in names]),
                 block_stops=np.array([win.feature_slices[n].stop for n in names]),
                 **{n: getattr(win, n) for n in _WINDOW_ARRAYS})


def load_windows(path):
    """Read windows written by save_windows."""
    with np.load(path, allow_pickle=False) as z:
        slices = {str(n): slice(int(a), int(b))
                  for n, a, b in zip(z["block_names"], z["block_starts"], z["block_stops"])}
        return Windows(labels=tuple(str(l) for l in z["labels"]), feature_slices=slices,
                       **{n: z[n] for n in _WINDOW_ARRAYS})
