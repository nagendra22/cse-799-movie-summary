"""Tests for reelmo.loader.

Unit tests build a tiny synthetic movie in tmp_path with the same HDF5 layout as REELMO.
Integration tests read data/extracted/ and are skipped when a movie is not extracted.
"""
from pathlib import Path

import h5py
import numpy as np
import pytest

from reelmo.loader import (FEATURE_BLOCKS, LABELS, concat_windows, find_movie_dirs,
                           load_movie, make_windows, smooth_targets)

EXTRACTED = Path(__file__).resolve().parents[1] / "data" / "extracted"
DIMS = {"fc6": 6, "fc1": 5, "gpt3": 4, "power": 3}


N_RATERS = 4
J = np.arange(20)


def fraction(t):
    """Expected rater-fraction target of the fake movie at timeline seconds t: (T, 20)."""
    return ((np.asarray(t)[:, None] + J) % (N_RATERS + 1) / N_RATERS).astype(np.float32)


def write_emotion(mdir, subject, movie, r, canonical, labels):
    """`canonical` has its columns in LABELS order; they are stored in `labels` order."""
    edir = mdir / "emotion-features" / subject
    edir.mkdir(parents=True, exist_ok=True)
    with h5py.File(edir / f"{subject}_{movie}_run-{r:02d}_emotion-features.h5", "w") as f:
        f["Ratings"] = canonical[:, [LABELS.index(l) if l in LABELS else 0 for l in labels]]
        f.create_dataset("TaggingCategories", data=np.array(labels, dtype=object)[:, None],
                         dtype=h5py.string_dtype())
        f["RatingsSamplingFrequency"] = np.array([[1.0]])


def write_fake_movie(root, movie="fake-movie", run_lengths=(70, 95), label_order=None,
                     fs=1.0, hue=None):
    """Synthetic movie with known values at timeline second t:

    * every feature column is t;
    * rater i reports label j (50 for even i, 100 for odd i) iff i < (t + j) % 5, so the
      rater-fraction target is fraction(t);
    * the subject-avg file holds t + j/100, deliberately different from the rater fraction.
    """
    mdir = root / movie
    labels = list(label_order or LABELS)
    t0 = 0
    for r, n in enumerate(run_lengths, start=1):
        t = np.arange(t0, t0 + n, dtype=np.float32)
        write_emotion(mdir, "subject-avg", movie, r, t[:, None] + J.astype(np.float32) / 100, labels)
        count = (np.arange(t0, t0 + n)[:, None] + J) % (N_RATERS + 1)
        for i in range(N_RATERS):
            level = 50.0 if i % 2 == 0 else 100.0
            write_emotion(mdir, f"rater{i}", movie, r,
                          np.where(i < count, level, 0.0).astype(np.float32), labels)
        for block, (folder, suffix, datasets) in FEATURE_BLOCKS.items():
            (mdir / folder).mkdir(parents=True, exist_ok=True)
            with h5py.File(mdir / folder / f"{movie}_run-{r:02d}_{suffix}.h5", "w") as f:
                f["SamplingFrequency"] = np.array([[fs]])
                for d in datasets:
                    if d == "hue":
                        f[d] = (np.zeros(n, np.float32) if hue is None
                                else np.asarray(hue[t0:t0 + n], np.float32))[:, None]
                    else:
                        f[d] = np.repeat(t[:, None], DIMS.get(d, 1), axis=1)
        t0 += n
    return mdir


@pytest.fixture
def fake(tmp_path):
    return write_fake_movie(tmp_path)


# ------------------------------------------------------------------ stitching and joining

def test_runs_are_stitched_in_order(fake):
    tl = load_movie(fake)
    assert tl.movie == "fake-movie"
    assert tl.n_seconds == 165
    assert tl.run.tolist() == [1] * 70 + [2] * 95
    assert tl.t_in_run.tolist() == list(range(70)) + list(range(95))


def test_features_and_targets_share_the_timeline(fake):
    tl = load_movie(fake)
    t = np.arange(165, dtype=np.float32)
    for block, dim in [("vgg19", 6), ("vggish", 5), ("gpt3", 4), ("power", 3)]:
        assert tl.features[block].shape == (165, dim)
        assert np.array_equal(tl.features[block][:, 0], t)
    assert tl.targets.shape == (165, 20)
    assert np.allclose(tl.targets, fraction(np.arange(165)))


# -------------------------------------------------------------------------------- targets

def test_default_target_is_fraction_of_raters_with_rating_above_zero(fake):
    tl = load_movie(fake)
    assert tl.target == "rater-fraction" and tl.n_raters == N_RATERS
    assert set(np.unique(tl.targets).tolist()) == {0.0, 0.25, 0.5, 0.75, 1.0}
    # at t=0, label 3: (0 + 3) % 5 = 3 of 4 raters, two at intensity 50 and one at 100
    assert tl.targets[0, 3] == 0.75


def test_subject_avg_target_returns_the_file_as_is(fake):
    tl = load_movie(fake, target="subject-avg")
    t = np.arange(165, dtype=np.float32)
    assert tl.target == "subject-avg"
    assert np.allclose(tl.targets[:, 0], t)
    assert np.allclose(tl.targets[:, 19], t + 0.19)


def test_unknown_target_raises(fake):
    with pytest.raises(ValueError, match="unknown target"):
        load_movie(fake, target="mean-intensity")


def test_rater_with_missing_run_raises(fake):
    (fake / "emotion-features" / "rater2" / "rater2_fake-movie_run-02_emotion-features.h5").unlink()
    with pytest.raises(FileNotFoundError, match="rater2"):
        load_movie(fake)
    assert load_movie(fake, target="subject-avg").n_seconds == 165   # not affected


def test_rater_length_mismatch_raises(fake):
    p = fake / "emotion-features" / "rater3" / "rater3_fake-movie_run-01_emotion-features.h5"
    with h5py.File(p, "a") as f:
        del f["Ratings"]
        f["Ratings"] = np.zeros((69, 20), np.float32)
    with pytest.raises(ValueError, match="rater3"):
        load_movie(fake)


def test_rater_fraction_works_without_subject_avg_files(fake):
    for p in (fake / "emotion-features" / "subject-avg").iterdir():
        p.unlink()
    assert np.allclose(load_movie(fake).targets, fraction(np.arange(165)))
    with pytest.raises(FileNotFoundError):
        load_movie(fake, target="subject-avg")


def test_global_block_columns_and_hue_as_sin_cos(tmp_path):
    hue = np.full(165, np.pi / 2, np.float32)
    tl = load_movie(write_fake_movie(tmp_path, hue=hue))
    g = tl.features["global"]
    assert g.shape == (165, 5)                      # lightness, contrast, chroma, sin, cos
    assert np.array_equal(g[:, 0], np.arange(165, dtype=np.float32))
    assert np.allclose(g[:, 3], 1.0) and np.allclose(g[:, 4], 0.0, atol=1e-6)


def test_hue_average_is_circular(tmp_path):
    # hue alternating just below +pi and just above -pi is "near pi", not "near 0"
    hue = np.where(np.arange(165) % 2 == 0, np.pi - 0.01, -np.pi + 0.01)
    win = make_windows(load_movie(write_fake_movie(tmp_path, hue=hue)), smooth_width=1)
    g = win.X[:, win.feature_slices["global"]]
    assert np.allclose(g[:, 4], -1.0, atol=1e-3)    # cos
    assert np.allclose(g[:, 3], 0.0, atol=1e-3)     # sin


def test_target_columns_are_reordered_by_label_name(tmp_path):
    mdir = write_fake_movie(tmp_path, label_order=LABELS[::-1])
    tl = load_movie(mdir)
    assert tl.labels == LABELS
    assert np.allclose(tl.targets, fraction(np.arange(165)))
    avg = load_movie(mdir, target="subject-avg").targets
    assert np.allclose(avg[:, 19] - avg[:, 0], 0.19, atol=1e-4)


def test_feature_subset(fake):
    tl = load_movie(fake, features=("power", "global"))
    assert list(tl.features) == ["power", "global"]
    with pytest.raises(ValueError, match="unknown feature"):
        load_movie(fake, features=("nope",))


def test_length_mismatch_raises(fake):
    p = fake / "acoustic-features" / "fake-movie_run-02_power-spectrum.h5"
    with h5py.File(p, "a") as f:
        del f["power"]
        f["power"] = np.zeros((94, 3), np.float32)
    with pytest.raises(ValueError, match="94 samples"):
        load_movie(fake)


def test_missing_feature_run_raises(fake):
    (fake / "semantic-features" / "fake-movie_run-02_gpt3.h5").unlink()
    with pytest.raises(FileNotFoundError, match="gpt3"):
        load_movie(fake)


def test_non_1hz_raises(tmp_path):
    with pytest.raises(ValueError, match="1 Hz"):
        load_movie(write_fake_movie(tmp_path, fs=2.0))


def test_unexpected_labels_raise(tmp_path):
    bad = ("NOIA",) + LABELS[1:]
    with pytest.raises(ValueError, match="labels"):
        load_movie(write_fake_movie(tmp_path, label_order=bad))


def test_no_emotion_files_raises(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        load_movie(tmp_path / "empty")


# ------------------------------------------------------------------------------ smoothing

RUN = np.array([1] * 10 + [2] * 10)


def test_smoothing_width_one_is_identity():
    y = np.random.default_rng(0).random((20, 3)).astype(np.float32)
    assert np.array_equal(smooth_targets(y, RUN, width=1), y)


def test_smoothing_impulse_and_edges():
    y = np.zeros((20, 1), np.float32)
    y[5] = 1.0      # middle of run 1
    y[10] = 1.0     # first second of run 2
    s = smooth_targets(y, RUN, width=3)[:, 0]
    assert np.allclose(s[4:7], 1 / 3) and s[3] == 0 and s[7] == 0
    assert np.isclose(s[10], 1 / 2)   # edge: mean over the 2 seconds that exist
    assert np.isclose(s[11], 1 / 3)
    assert s[9] == 0                  # nothing leaks back into run 1


def test_smoothing_does_not_cross_run_boundaries():
    y = np.repeat(np.array([0.0, 1.0], np.float32), 10)[:, None]   # run 1 = 0, run 2 = 1
    assert np.array_equal(smooth_targets(y, RUN, width=7), y)


def test_smoothing_preserves_constants_and_reduces_variance():
    const = np.full((20, 2), 0.3, np.float32)
    assert np.allclose(smooth_targets(const, RUN, width=5), 0.3)
    y = np.random.default_rng(1).random((20, 2)).astype(np.float32)
    assert smooth_targets(y, RUN, width=5).var() < y.var()


@pytest.mark.parametrize("width", [0, 2, -3])
def test_smoothing_rejects_bad_width(width):
    with pytest.raises(ValueError):
        smooth_targets(np.zeros((20, 1), np.float32), RUN, width=width)


# ------------------------------------------------------------------------------ windowing

def test_windows_stay_inside_runs_and_drop_the_remainder(fake):
    win = make_windows(load_movie(fake), window=30, smooth_width=1)
    # run 1: 70 s -> 2 windows (10 s dropped); run 2: 95 s -> 3 windows (5 s dropped)
    assert len(win) == 5
    assert win.run.tolist() == [1, 1, 2, 2, 2]
    assert win.start.tolist() == [0, 30, 70, 100, 130]
    assert win.start_in_run.tolist() == [0, 30, 0, 30, 60]
    assert win.n_seconds.tolist() == [30] * 5
    assert win.movie.tolist() == ["fake-movie"] * 5


def test_window_values_are_means_over_the_window(fake):
    win = make_windows(load_movie(fake, target="subject-avg"), window=30, smooth_width=1)
    # feature value at second t is t, so the mean over [s, s+30) is s + 14.5
    assert np.allclose(win.X[:, win.feature_slices["vgg19"]], (win.start + 14.5)[:, None])
    assert win.X.shape == (5, 6 + 5 + 4 + 3 + 5)
    assert np.allclose(win.y[:, 0], win.start + 14.5)
    assert np.allclose(win.y[:, 7], win.start + 14.5 + 0.07, atol=1e-4)
    # default target: (t + j) % 5 / 4 cycles every 5 s, so every 30 s mean is exactly 0.5
    assert np.allclose(make_windows(load_movie(fake), window=30, smooth_width=1).y, 0.5)


def test_window_targets_use_smoothed_values(fake):
    tl = load_movie(fake)
    win = make_windows(tl, window=30, smooth_width=11)
    expected = smooth_targets(tl.targets, tl.run, 11)[30:60].mean(axis=0)
    assert np.allclose(win.y[1], expected, atol=1e-4)


def test_keep_partial_windows(fake):
    win = make_windows(load_movie(fake), window=30, smooth_width=1, drop_partial=False)
    assert win.n_seconds.tolist() == [30, 30, 10, 30, 30, 30, 5]
    assert win.n_seconds.sum() == 165


def test_skip_run_start(fake):
    win = make_windows(load_movie(fake), window=30, smooth_width=1, skip_run_start=30)
    assert win.start_in_run.tolist() == [30, 30, 60]
    assert win.start.tolist() == [30, 100, 130]


def test_nan_seconds_raise_only_when_inside_a_window(fake):
    tl = load_movie(fake)
    tl.features["power"][65] = np.nan                 # second 65 is in run 1's dropped remainder
    assert np.isfinite(make_windows(tl, window=30, smooth_width=1).X).all()
    with pytest.raises(ValueError, match="non-finite 'power'"):
        make_windows(tl, window=30, smooth_width=1, drop_partial=False)
    tl.features["global"][10] = np.nan
    with pytest.raises(ValueError, match="non-finite 'global'.*second 0"):
        make_windows(tl, window=30, smooth_width=1)


def test_no_windows_raises(fake):
    with pytest.raises(ValueError, match="no windows"):
        make_windows(load_movie(fake), window=200)


def test_concat_windows_keeps_movie_groups(tmp_path):
    a = make_windows(load_movie(write_fake_movie(tmp_path, "movie-a")))
    b = make_windows(load_movie(write_fake_movie(tmp_path, "movie-b", run_lengths=(40,))))
    both = concat_windows([a, b])
    assert len(both) == 6
    assert both.movie.tolist() == ["movie-a"] * 5 + ["movie-b"]
    assert both.X.shape == (6, a.X.shape[1]) and both.y.shape == (6, 20)
    with pytest.raises(ValueError):
        concat_windows([a, make_windows(load_movie(tmp_path / "movie-b", features=("power",)))])


def test_find_movie_dirs(tmp_path):
    write_fake_movie(tmp_path / "arc-a" / "REELMO", "movie-a")
    write_fake_movie(tmp_path / "arc-b" / "REELMO", "movie-b")
    assert [p.name for p in find_movie_dirs(tmp_path)] == ["movie-a", "movie-b"]


# --------------------------------------------------------------- real data (if extracted)

REAL = find_movie_dirs(EXTRACTED)


@pytest.mark.skipif(not REAL, reason="no extracted movies under data/extracted")
@pytest.mark.parametrize("movie_dir", REAL, ids=lambda p: p.name)
def test_real_movie_loads_and_windows(movie_dir):
    tl = load_movie(movie_dir)
    assert tl.targets.shape == (tl.n_seconds, 20)
    assert tl.targets.min() >= 0 and tl.targets.max() <= 1
    assert {b: x.shape[1] for b, x in tl.features.items()} == {
        "vgg19": 4096, "vggish": 4096, "gpt3": 4096, "power": 449, "global": 5}
    assert all(len(x) == tl.n_seconds for x in tl.features.values())
    # a few seconds are NaN in some files (DATA_NOTES.md); they must stay rare and out of the windows
    assert sum(int((~np.isfinite(x)).any(axis=1).sum()) for x in tl.features.values()) <= 5
    win = make_windows(tl)
    run_len = {int(r): int((tl.run == r).sum()) for r in np.unique(tl.run)}
    assert len(win) == sum(n // 30 for n in run_len.values())
    assert win.X.shape == (len(win), 12742) and np.isfinite(win.X).all()
    assert win.y.min() >= 0 and win.y.max() <= 1
    assert ((win.start_in_run + 30) <= np.array([run_len[int(r)] for r in win.run])).all()


@pytest.mark.skipif(not REAL, reason="no extracted movies under data/extracted")
@pytest.mark.parametrize("movie_dir", REAL, ids=lambda p: p.name)
def test_real_subject_avg_is_rater_fraction_rescaled_by_its_movie_maximum(movie_dir):
    """Why rater-fraction is the default: subject-avg is count / (largest count in the movie)."""
    frac = load_movie(movie_dir, features=()).targets
    avg = load_movie(movie_dir, features=(), target="subject-avg").targets
    assert np.allclose(np.round(frac * 10), frac * 10, atol=1e-5)     # tenths: 10 raters
    assert np.isclose(avg.max(), 1.0)
    assert np.allclose(avg * frac.max(), frac, atol=1e-5)


def test_cloverfield_matches_data_notes():
    mdir = EXTRACTED / "10-cloverfield-lane" / "REELMO" / "10-cloverfield-lane"
    if not mdir.exists():
        pytest.skip("10-cloverfield-lane not extracted")
    tl = load_movie(mdir, features=("global",))
    assert tl.n_seconds == 5826
    assert [int((tl.run == r).sum()) for r in (1, 2, 3, 4)] == [1414, 1260, 1424, 1728]
    assert np.isclose(tl.targets[:, LABELS.index("AGITAZIONE")].mean(), 0.4444, atol=1e-4)
    assert len(make_windows(tl)) == 47 + 42 + 47 + 57


def test_save_and_load_windows_round_trip(tmp_path):
    from reelmo.loader import Windows, load_windows, save_windows
    rng = np.random.default_rng(0)
    win = Windows(labels=LABELS, feature_slices={"a": slice(0, 3), "b": slice(3, 5)},
                  X=rng.normal(size=(6, 5)).astype(np.float32), y=rng.random((6, 20)).astype(np.float32),
                  movie=np.repeat(["m1", "m2"], 3), run=np.array([1, 1, 2, 1, 2, 2]),
                  start=np.arange(6) * 30, start_in_run=np.arange(6) * 30, n_seconds=np.full(6, 30))
    path = tmp_path / "w.npz"
    save_windows(win, path)
    back = load_windows(path)
    assert back.labels == win.labels and back.feature_slices == win.feature_slices
    for name in ("X", "y", "movie", "run", "start", "start_in_run", "n_seconds"):
        assert np.array_equal(getattr(back, name), getattr(win, name)), name
    assert back.X.dtype == np.float32 and len(back) == 6
