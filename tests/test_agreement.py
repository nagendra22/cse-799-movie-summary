"""Tests for reelmo.agreement (synthetic data; fast)."""
import numpy as np
import pytest

from reelmo.agreement import ceiling, rater_windows, spearman_brown, split_half
from reelmo.loader import load_movie, make_windows
from test_loader import N_RATERS, write_fake_movie


def noisy_raters(n_raters=10, n_windows=4000, noise_sd=2.0, seed=0):
    """Every rater = the same signal (variance 1) + their own noise."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(n_windows, 1))
    return signal + noise_sd * rng.normal(size=(n_raters, n_windows, 1))


def test_every_split_is_used_once():
    rng = np.random.default_rng(0)
    for n, want in ((2, 1), (4, 3), (5, 10), (10, 126)):
        assert split_half(rng.normal(size=(n, 30, 2)))[2] == want
    with pytest.raises(ValueError, match="at least 2 raters"):
        split_half(rng.normal(size=(1, 30, 2)))


def test_identical_raters_agree_perfectly_and_unrelated_raters_do_not():
    rng = np.random.default_rng(1)
    same = np.repeat(rng.normal(size=(1, 200, 3)), 6, axis=0)
    r, unusable, _ = split_half(same)
    assert np.allclose(r, 1.0) and np.all(unusable == 0)
    r, _, _ = split_half(rng.normal(size=(10, 4000, 3)))
    assert np.abs(r).max() < 0.05


def test_measured_agreement_and_both_estimates_match_the_known_noise_level():
    W = noisy_raters(noise_sd=2.0)                 # signal variance 1, noise variance 4 per rater
    r, _, _ = split_half(W)
    assert r[0] == pytest.approx(1 / (1 + 4 / 5), abs=0.03)                    # two halves of 5
    assert spearman_brown(r)[0] == pytest.approx(1 / (1 + 4 / 10), abs=0.03)   # two groups of 10
    # the ceiling: the noise-free signal against the label of all 10 raters
    rng = np.random.default_rng(0)
    signal = rng.normal(size=(4000, 1))            # same seed, so this is the signal inside W
    actual = np.corrcoef(signal[:, 0], W.mean(axis=0)[:, 0])[0, 1]
    assert ceiling(r)[0] == pytest.approx(actual, abs=0.03)


def test_an_emotion_that_one_half_never_reports_is_marked_unusable():
    rng = np.random.default_rng(2)
    W = rng.normal(size=(4, 50, 2))
    W[:, :, 1] = 0.0                               # nobody ever reports emotion 1
    W[0, :, 1] = rng.random(50)                    # except rater 0: the other half is always flat
    r, unusable, _ = split_half(W)
    assert np.isfinite(r[0]) and unusable[0] == 0
    assert np.isnan(r[1]) and unusable[1] == 1.0
    assert ceiling(np.array([-0.2, 0.0]))[0] == 0.0


def test_rater_windows_average_to_the_project_label(tmp_path):
    mdir = write_fake_movie(tmp_path)
    W = rater_windows(mdir, window=30, skip_run_start=10)
    win = make_windows(load_movie(mdir), window=30, smooth_width=1, skip_run_start=10)
    assert W.shape == (N_RATERS, len(win), 20)
    assert np.allclose(W.mean(axis=0), win.y, atol=1e-6)
    assert set(np.unique(rater_windows(mdir, window=1)).tolist()) <= {0.0, 1.0}   # one second: reported or not
