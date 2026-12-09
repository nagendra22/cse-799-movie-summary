"""Tests for reelmo.baselines (synthetic data only; fast)."""
import numpy as np
import pytest

from reelmo.baselines import (bootstrap_mean_ci, circular_shift_p, group_folds, lomo_cv, movie_folds,
                              pearson_columns, ridge_path, rmse_columns, select_alpha)


def linear_movies(n_per_movie=60, p=8, k=3, noise=0.1, seed=0):
    """Three movies whose targets are the same linear function of the features plus noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(3 * n_per_movie, p))
    W = rng.normal(size=(p, k))
    Y = X @ W + noise * rng.normal(size=(len(X), k))
    movies = np.repeat(["a", "b", "c"], n_per_movie)
    return X, Y, movies


# ---------------------------------------------------------------------------------- metrics

def test_pearson_matches_numpy_and_handles_perfect_cases():
    rng = np.random.default_rng(0)
    y, p = rng.normal(size=(50, 3)), rng.normal(size=(50, 3))
    expected = [np.corrcoef(y[:, j], p[:, j])[0, 1] for j in range(3)]
    assert np.allclose(pearson_columns(y, p), expected)
    assert np.allclose(pearson_columns(y, 2 * y + 1), 1.0)
    assert np.allclose(pearson_columns(y, -y), -1.0)


def test_pearson_is_nan_for_constant_columns():
    y = np.random.default_rng(0).normal(size=(30, 2))
    p = y.copy()
    p[:, 1] = 0.1 + 0.2                       # constant prediction (not exactly representable)
    r = pearson_columns(y, p)
    assert np.isclose(r[0], 1.0) and np.isnan(r[1])
    assert np.isnan(pearson_columns(p, y)[1])  # constant target too


def test_rmse_columns():
    y = np.zeros((4, 2))
    p = np.array([[1, 0], [1, 0], [1, 2], [1, 2]], float)
    assert np.allclose(rmse_columns(y, p), [1.0, np.sqrt(2)])


# ------------------------------------------------------------------------------------ ridge

@pytest.mark.parametrize("n,p", [(40, 6), (12, 30)])     # more rows than features, and fewer
def test_ridge_matches_the_closed_form(n, p):
    rng = np.random.default_rng(1)
    Xtr, Ytr, Xte = rng.normal(size=(n, p)), rng.normal(size=(n, 2)), rng.normal(size=(7, p))
    alphas = [0.5, 10.0]
    mu, sd, ym = Xtr.mean(0), Xtr.std(0), Ytr.mean(0)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    got = ridge_path(Xtr, Ytr, Xte, alphas)
    assert got.shape == (2, 7, 2)
    for a, g in zip(alphas, got):
        w = np.linalg.solve(A.T @ A + a * np.eye(p), A.T @ (Ytr - ym))
        assert np.allclose(g, B @ w + ym)


def test_huge_penalty_gives_the_training_mean():
    X, Y, _ = linear_movies()
    pred = ridge_path(X[:100], Y[:100], X[100:], [1e15])[0]
    assert np.allclose(pred, Y[:100].mean(axis=0), atol=1e-6)


def test_ridge_scaling_comes_from_training_rows_only():
    X, Y, _ = linear_movies()
    both = ridge_path(X[:100], Y[:100], X[100:], [1.0])[0]
    first_only = ridge_path(X[:100], Y[:100], X[100:101], [1.0])[0]
    assert np.allclose(both[:1], first_only)      # a test row's prediction ignores other test rows


def test_ridge_ignores_feature_scale_and_constant_features():
    X, Y, _ = linear_movies()
    X2 = np.hstack([X * 1000.0, np.ones((len(X), 1))])     # rescaled, plus a zero-variance column
    a = ridge_path(X[:100], Y[:100], X[100:], [1.0])
    b = ridge_path(X2[:100], Y[:100], X2[100:], [1.0])
    assert np.isfinite(b).all() and np.allclose(a, b)


# -------------------------------------------------------------------------- cross-validation

def test_movie_folds_never_mix_movies():
    movies = np.array(["b", "a", "c", "a", "b", "c", "c"])
    folds = list(movie_folds(movies))
    assert [m for m, _, _ in folds] == ["a", "b", "c"]
    for m, tr, te in folds:
        assert set(movies[te]) == {m} and m not in set(movies[tr])
        assert (tr ^ te).all()
    assert np.sum([te for _, _, te in folds], axis=0).tolist() == [1] * 7   # each row tested once


def test_select_alpha_prefers_small_penalty_for_signal_and_large_for_noise():
    X, Y, movies = linear_movies(noise=0.01)
    alphas = (1e-2, 1e0, 1e2, 1e4, 1e6)
    best, mse = select_alpha(X, Y, movies, alphas)
    assert best <= 1e0 and mse.shape == (5, 3)
    noise = np.random.default_rng(5).normal(size=Y.shape)
    assert select_alpha(X, noise, movies, alphas)[0] >= 1e2
    with pytest.raises(ValueError, match="at least 2"):
        select_alpha(X[:60], Y[:60], movies[:60], alphas)


def test_lomo_cv_ridge_recovers_a_linear_signal_and_beats_the_mean():
    X, Y, movies = linear_movies()
    res = lomo_cv(X, Y, movies, alphas=(1e-2, 1e0, 1e2, 1e4))
    assert res.movies == ("a", "b", "c") and set(res.alpha) == {"a", "b", "c"}
    for m in res.movies:
        te = movies == m
        assert (pearson_columns(Y[te], res.pred_ridge[te]) > 0.95).all()
        assert (rmse_columns(Y[te], res.pred_ridge[te]) < rmse_columns(Y[te], res.pred_mean[te])).all()


def test_lomo_cv_mean_baseline_is_the_other_movies_mean():
    X, Y, movies = linear_movies()
    res = lomo_cv(X, Y, movies, alphas=(1.0, 100.0))
    for m in res.movies:
        te = movies == m
        assert np.allclose(res.pred_mean[te], Y[~te].mean(axis=0))
        assert np.isnan(pearson_columns(Y[te], res.pred_mean[te])).all()   # constant: r undefined


def test_lomo_cv_predictions_do_not_depend_on_the_held_out_targets():
    """Leak check: scrambling one movie's targets must not change that movie's predictions."""
    X, Y, movies = linear_movies()
    alphas = (1e-2, 1e0, 1e2, 1e4)
    before = lomo_cv(X, Y, movies, alphas)
    Y2 = Y.copy()
    a = movies == "a"
    Y2[a] = np.random.default_rng(9).normal(size=Y[a].shape) * 50
    after = lomo_cv(X, Y2, movies, alphas)
    assert before.alpha["a"] == after.alpha["a"]
    assert np.array_equal(before.pred_ridge[a], after.pred_ridge[a])
    assert np.array_equal(before.pred_mean[a], after.pred_mean[a])
    assert not np.allclose(before.pred_mean[~a], after.pred_mean[~a])       # others did use them


def test_lomo_cv_needs_three_movies():
    X, Y, movies = linear_movies()
    two = movies != "c"
    with pytest.raises(ValueError, match="at least 3 movies"):
        lomo_cv(X[two], Y[two], movies[two])


# --------------------------------------------------------------------------- chance level

def test_circular_shift_p_values():
    rng = np.random.default_rng(3)
    y = np.cumsum(rng.normal(size=(120, 2)), axis=0)        # slowly varying, like emotion curves
    p = y.copy()
    p[:, 1] = 0.3                                           # constant prediction
    pv = circular_shift_p(y, p, min_shift=10)
    assert np.isclose(pv[0], 1 / (1 + 101))                 # perfect prediction beats every shift
    assert np.isnan(pv[1])
    worst = circular_shift_p(y[:, :1], -y[:, :1], min_shift=10)
    assert worst[0] == 1.0                                  # r = -1 is below every shifted r


def test_circular_shift_needs_enough_windows():
    y = np.random.default_rng(0).normal(size=(25, 1))
    with pytest.raises(ValueError, match="too few windows"):
        circular_shift_p(y, y, min_shift=10)


# ------------------------------------------------------------------ inner folds, intervals

def test_group_folds_keep_movies_whole_and_cap_the_number_of_folds():
    movies = np.repeat([f"m{i:02d}" for i in range(13)], 4)
    folds = list(group_folds(movies, max_folds=5))
    assert len(folds) == 5
    for tr, va in folds:
        assert (tr ^ va).all() and not set(movies[tr]) & set(movies[va])
    assert np.sum([va for _, va in folds], axis=0).tolist() == [1] * len(movies)   # validated once
    assert sorted(len(set(movies[va])) for _, va in folds) == [2, 2, 3, 3, 3]


def test_group_folds_equal_leave_one_movie_out_for_few_movies():
    movies = np.array(["b", "a", "c", "a", "b", "c", "c"])
    got = [(tr.tolist(), va.tolist()) for tr, va in group_folds(movies, max_folds=5)]
    want = [(tr.tolist(), te.tolist()) for _, tr, te in movie_folds(movies)]
    assert got == want
    with pytest.raises(ValueError, match="at least 2"):
        list(group_folds(np.array(["a", "a"])))


def test_bootstrap_mean_ci():
    v = np.random.default_rng(0).normal(loc=1.0, scale=0.5, size=40)
    mean, lo, hi = bootstrap_mean_ci(v)
    assert np.isclose(mean, v.mean()) and lo < mean < hi and lo > 0.6 and hi < 1.4
    assert bootstrap_mean_ci(v) == bootstrap_mean_ci(v)                 # seeded
    assert bootstrap_mean_ci(np.r_[v, np.nan])[0] == pytest.approx(mean)   # NaN dropped
    assert bootstrap_mean_ci([2.0, 2.0, 2.0]) == (2.0, 2.0, 2.0)
    with pytest.raises(ValueError):
        bootstrap_mean_ci([1.0])
