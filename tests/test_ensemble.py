"""Tests for reelmo.ensemble (synthetic data; fast)."""
import numpy as np
import pytest

from reelmo.baselines import pearson_columns
from reelmo.ensemble import average_predictions


def test_average_is_the_plain_mean_and_leaves_inputs_alone():
    a, b, c = np.array([[1.0, 2.0]]), np.array([[3.0, 6.0]]), np.array([[5.0, 1.0]])
    assert np.allclose(average_predictions(a, b), [[2.0, 4.0]])
    assert np.allclose(average_predictions(a, b, c), [[3.0, 3.0]])
    assert np.array_equal(a, [[1.0, 2.0]]) and np.array_equal(b, [[3.0, 6.0]])
    assert average_predictions(a.astype(np.float32), b).dtype == np.float64


def test_bad_inputs_are_refused():
    a = np.zeros((4, 3))
    with pytest.raises(ValueError, match="at least 2"):
        average_predictions(a)
    with pytest.raises(ValueError, match="differ in shape"):
        average_predictions(a, np.zeros((4, 2)))
    bad = a.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        average_predictions(a, bad)


def test_models_with_different_mistakes_gain_and_copies_do_not():
    rng = np.random.default_rng(0)
    truth = rng.normal(size=(5000, 4))
    a = truth + 2.0 * rng.normal(size=truth.shape)        # same signal, separate noise
    b = truth + 2.0 * rng.normal(size=truth.shape)
    r_a, r_b = pearson_columns(truth, a), pearson_columns(truth, b)
    r_avg = pearson_columns(truth, average_predictions(a, b))
    assert np.all(r_avg > np.maximum(r_a, r_b) + 0.05)
    # signal variance 1, noise variance 4: r = 1/sqrt(5) alone and 1/sqrt(3) for the average
    assert np.allclose(r_a, 1 / np.sqrt(5), atol=0.03) and np.allclose(r_avg, 1 / np.sqrt(3), atol=0.03)
    assert np.allclose(pearson_columns(truth, average_predictions(a, a)), r_a)
