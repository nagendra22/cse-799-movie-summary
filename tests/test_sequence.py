"""Tests for reelmo.sequence (synthetic data only)."""
import numpy as np
import pytest

import reelmo.sequence as seq
from reelmo.baselines import pearson_columns, ridge_path
from reelmo.sequence import (GRUConfig, fit_reducer, lomo_cv_sequence, run_sequences,
                             single_window_sequences, train_gru)

SMALL = GRUConfig(hidden=8, dropout=0.1, lr=1e-2, max_epochs=30, n_components=3)


def toy(n_movies=4, runs=2, length=20, p=6, k=3, seed=0):
    """Movies with `runs` runs of `length` windows; targets are a linear function of the features."""
    rng = np.random.default_rng(seed)
    n = n_movies * runs * length
    X = rng.normal(size=(n, p)).astype(np.float32)
    Y = X @ rng.normal(size=(p, k)) * 0.1 + 0.3 + 0.01 * rng.normal(size=(n, k))
    movie = np.repeat([f"m{i}" for i in range(n_movies)], runs * length)
    run = np.tile(np.repeat(np.arange(1, runs + 1), length), n_movies)
    start = np.tile(np.arange(runs * length) * 30, n_movies)
    return X, Y, movie, run, start, {"a": slice(0, 4), "global": slice(4, 6)}


# ------------------------------------------------------------------------- compression

@pytest.mark.parametrize("n,p", [(50, 8), (10, 40)])        # more rows than columns, and fewer
def test_reducer_gives_unit_variance_uncorrelated_components(n, p):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, p)) @ rng.normal(size=(p, p))
    red = fit_reducer(X, {"a": slice(0, p)}, n_components=4)
    Z = red.transform(X)
    assert Z.shape == (n, 4) and Z.dtype == np.float32 and red.n_out == 4
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-4)
    assert np.allclose(Z.T @ Z / n, np.eye(4), atol=1e-3)
    # same subspace and order as an SVD of the standardised data
    A = (X - X.mean(0)) / X.std(0)
    U = np.linalg.svd(A, full_matrices=False)[0][:, :4] * np.sqrt(n)
    assert np.allclose(np.abs((U * Z).mean(axis=0)), 1, atol=1e-3)


def test_reducer_keeps_raw_blocks_and_uses_training_statistics_only():
    X, *_ , slices = toy()
    X[:, 3] = 7.0                                            # a constant column must not break it
    red = fit_reducer(X[:80], slices, n_components=2)
    Z = red.transform(X)
    assert Z.shape == (len(X), 2 + 2) and np.isfinite(Z).all()
    want = (X[:, 4:6] - X[:80, 4:6].mean(0)) / X[:80, 4:6].std(0)      # raw block: z-score only
    assert np.allclose(Z[:, 2:], want, atol=1e-5)
    assert np.array_equal(red.transform(X[100:101]), Z[100:101])       # row by row, no test statistics


# --------------------------------------------------------------------------- sequences

def test_run_sequences_never_mix_runs_or_movies_and_are_in_time_order():
    X, Y, movie, run, start, _ = toy()
    order = np.random.default_rng(1).permutation(len(movie))           # shuffled rows
    movie, run, start = movie[order], run[order], start[order]
    seqs = run_sequences(movie, run, start)
    assert len(seqs) == 4 * 2 and sorted(np.concatenate(seqs).tolist()) == list(range(len(movie)))
    for s in seqs:
        assert len(set(movie[s])) == 1 and len(set(run[s])) == 1
        assert (np.diff(start[s]) > 0).all()


def test_single_window_sequences():
    assert [s.tolist() for s in single_window_sequences(3)] == [[0], [1], [2]]


# ------------------------------------------------------------------------------- model

def test_training_is_repeatable_and_predictions_keep_row_order():
    X, Y, movie, run, start, slices = toy()
    Z = fit_reducer(X, slices, 3).transform(X)
    seqs = run_sequences(movie, run, start)
    a = train_gru(Z, Y, seqs, SMALL, seed=3).predict(Z, seqs)
    b = train_gru(Z, Y, seqs, SMALL, seed=3).predict(Z, seqs)
    c = train_gru(Z, Y, seqs, SMALL, seed=4).predict(Z, seqs)
    assert a.shape == Y.shape and np.array_equal(a, b) and not np.allclose(a, c)
    # rows given in another order get the same predictions, row for row
    perm = np.random.default_rng(2).permutation(len(Z))
    t = train_gru(Z, Y, seqs, SMALL, seed=3)
    shuffled = t.predict(Z[perm], run_sequences(movie[perm], run[perm], start[perm]))
    assert np.allclose(shuffled, t.predict(Z, seqs)[perm], atol=1e-6)
    # only rows covered by the sequences are predicted
    part = t.predict(Z, seqs[:1])
    assert np.isfinite(part[seqs[0]]).all() and np.isnan(np.delete(part, seqs[0], axis=0)).all()


def test_validation_curve_and_fixed_epochs():
    X, Y, movie, run, start, slices = toy()
    Z = fit_reducer(X, slices, 3).transform(X)
    tr, va = movie != "m3", movie == "m3"
    s_tr, s_va = run_sequences(movie[tr], run[tr], start[tr]), run_sequences(movie[va], run[va], start[va])
    t = train_gru(Z[tr], Y[tr], s_tr, SMALL, val=(Z[va], Y[va], s_va))
    assert t.val_curve.shape == (30,) and t.val_curve[-1] < t.val_curve[0]
    assert train_gru(Z[tr], Y[tr], s_tr, SMALL, epochs=5).val_curve.shape == (0,)


def test_gru_uses_earlier_windows_where_ridge_and_the_no_memory_network_cannot():
    """Target = a function of the PREVIOUS window's features: only a model with memory can get it."""
    rng = np.random.default_rng(0)
    n_movies, runs, length, p = 5, 3, 40, 3
    X, _, movie, run, start, _ = toy(n_movies, runs, length, p=p)
    X = rng.normal(size=(len(movie), p)).astype(np.float32)
    w = rng.normal(size=(p, 2))
    Y = np.zeros((len(X), 2))
    for s in run_sequences(movie, run, start):
        Y[s[1:]] = X[s[:-1]] @ w
    tr, te = movie != "m4", movie == "m4"
    s_tr, s_te = run_sequences(movie[tr], run[tr], start[tr]), run_sequences(movie[te], run[te], start[te])
    cfg = GRUConfig(hidden=16, dropout=0.0, lr=1e-2, max_epochs=300)
    r_gru = pearson_columns(Y[te], train_gru(X[tr], Y[tr], s_tr, cfg).predict(X[te], s_te))
    one_tr, one_te = single_window_sequences(tr.sum()), single_window_sequences(te.sum())
    r_nomem = pearson_columns(Y[te], train_gru(X[tr], Y[tr], one_tr, cfg).predict(X[te], one_te))
    r_ridge = pearson_columns(Y[te], ridge_path(X[tr], Y[tr], X[te], [1.0])[0])
    assert (r_gru > 0.8).all()
    assert (np.abs(r_nomem) < 0.35).all() and (np.abs(r_ridge) < 0.35).all()


# -------------------------------------------------------------------------- comparison

def test_wins_needed_is_the_one_sided_sign_test_threshold():
    assert seq.wins_needed(14) == 11          # P(>=11 of 14) = 0.029, P(>=10 of 14) = 0.090
    assert seq.wins_needed(5) == 5            # P(5 of 5) = 0.031
    assert seq.wins_needed(3) == 4            # impossible with 3 movies: 1/8 is not below 0.05


def test_compare_per_movie_needs_both_most_movies_and_an_interval_off_zero():
    base = np.linspace(0.1, 0.2, 14)
    assert seq.compare_per_movie(base + 0.05, base)["verdict"] == "better"
    assert seq.compare_per_movie(base - 0.05, base)["verdict"] == "worse"
    # higher in 11 of 14 movies, but three large losses pull the mean difference to zero
    d = np.array([0.01] * 11 + [-0.2] * 3)
    out = seq.compare_per_movie(base + d, base)
    assert out["wins"] == 11 and out["needed"] == 11 and out["verdict"] == "no clear difference"
    # a clear mean difference carried by too few movies
    d = np.array([0.3] * 8 + [-0.01] * 6)
    out = seq.compare_per_movie(base + d, base)
    assert out["low"] > 0 and out["wins"] == 8 and out["verdict"] == "no clear difference"
    # movies without a score are left out
    a = base + 0.05
    a[0] = np.nan
    assert seq.compare_per_movie(a, base)["n"] == 13


# -------------------------------------------------------------------- cross-validation

def test_lomo_cv_sequence_shapes_and_learns_the_linear_signal():
    X, Y, movie, run, start, slices = toy()
    cfg = GRUConfig(hidden=8, dropout=0.1, lr=1e-2, max_epochs=60, n_components=4)   # 4 of 4: nothing lost
    res = lomo_cv_sequence(X, Y, movie, run, start, slices, cfg, seeds=(0, 1), alphas=(1e-2, 1.0, 100.0))
    assert res.movies == ("m0", "m1", "m2", "m3") and res.n_inputs == 4 + 2
    assert res.pred_gru_seeds.shape == (2,) + Y.shape
    for p in (res.pred_gru, res.pred_nomem, res.pred_ridge_small):
        assert p.shape == Y.shape and np.isfinite(p).all()
    assert np.allclose(res.pred_gru, res.pred_gru_seeds.mean(axis=0))
    assert all(1 <= e[k] <= cfg.max_epochs for e in res.epochs.values() for k in ("gru", "nomem"))
    for m in res.movies:
        te = movie == m
        assert (pearson_columns(Y[te], res.pred_ridge_small[te]) > 0.9).all()
        assert (pearson_columns(Y[te], res.pred_gru[te]) > 0.5).all()


def test_lomo_cv_sequence_does_not_depend_on_the_held_out_targets():
    """Leak check: scrambling one movie's targets must not change that movie's predictions."""
    X, Y, movie, run, start, slices = toy()
    kw = dict(cfg=SMALL, seeds=(0,), alphas=(1e-2, 1.0, 100.0))
    before = lomo_cv_sequence(X, Y, movie, run, start, slices, **kw)
    Y2 = Y.copy()
    a = movie == "m1"
    Y2[a] = np.random.default_rng(9).normal(size=Y[a].shape) * 50
    after = lomo_cv_sequence(X, Y2, movie, run, start, slices, **kw)
    assert before.epochs["m1"] == after.epochs["m1"] and before.alpha["m1"] == after.alpha["m1"]
    for name in ("pred_gru", "pred_nomem", "pred_ridge_small"):
        assert np.array_equal(getattr(before, name)[a], getattr(after, name)[a]), name
        assert not np.allclose(getattr(before, name)[~a], getattr(after, name)[~a]), name


def test_compression_is_fitted_on_training_movies_only(monkeypatch):
    X, Y, movie, run, start, slices = toy()
    X[:, 0] = np.arange(len(X))                        # column 0 identifies the row
    calls = []
    real = seq.fit_reducer
    monkeypatch.setattr(seq, "fit_reducer", lambda Xfit, *a, **k: (calls.append(Xfit[:, 0].astype(int)), real(Xfit, *a, **k))[1])
    res = lomo_cv_sequence(X, Y, movie, run, start, slices, SMALL, seeds=(0,), alphas=(1.0,))
    assert len(calls) == 4 * (3 + 1)                   # per held-out movie: 3 inner fits + 1 final
    for i, m in enumerate(res.movies):
        *inner, final = calls[4 * i: 4 * i + 4]
        assert sorted(final.tolist()) == np.flatnonzero(movie != m).tolist()
        for rows in inner:
            used = set(movie[rows])
            assert m not in used and len(used) == 2    # held-out movie and one validation movie excluded


def test_lomo_cv_sequence_needs_three_movies():
    X, Y, movie, run, start, slices = toy()
    two = np.isin(movie, ["m0", "m1"])
    with pytest.raises(ValueError, match="at least 3 movies"):
        lomo_cv_sequence(X[two], Y[two], movie[two], run[two], start[two], slices, SMALL)
