"""The words-only emotion model kept in one file: fitted once, then used on any film.

The model is the equal-weight average of ridge and the GRU on one block of text features
(reelmo.text_features), fitted the way a cross-validation fold fits them: the ridge penalty
and the number of GRU epochs are chosen by holding out whole training movies, then both are
refitted on all training movies. The file is a plain .npz (no pickle) with the numbers and
a description of how the features must be made.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .baselines import ALPHAS, group_folds, select_alpha
from .ensemble import average_predictions
from .sequence import EmotionGRU, GRUConfig, Reducer, Trained, fit_reducer, run_sequences, train_gru
from .solvers import REFERENCE
from .subtitles import per_second

FORMAT_VERSION = 1


@dataclass
class WordsModel:
    meta: dict                 # how the features are made, what the model was trained on
    ridge_mu: np.ndarray       # (p,) training mean of each feature
    ridge_sd: np.ndarray       # (p,)
    ridge_coef: np.ndarray     # (p, K) weights for the standardised features
    ridge_intercept: np.ndarray  # (K,)
    reducer: Reducer           # the compression in front of the GRU
    nets: list                 # one reelmo.sequence.Trained per seed

    def predict(self, X, seqs=None):
        """{"ridge", "gru", "average"}: (n, K) predictions for the windows in X.

        seqs: row indices of each stretch of consecutive windows, in time order
        (reelmo.sequence.run_sequences). Default: all rows are one stretch, in order.
        """
        X = np.asarray(X)
        seqs = [np.arange(len(X))] if seqs is None else seqs
        ridge = ((X.astype(np.float64) - self.ridge_mu) / self.ridge_sd) @ self.ridge_coef + self.ridge_intercept
        Z = self.reducer.transform(X)
        gru = np.mean([t.predict(Z, seqs) for t in self.nets], axis=0)
        return {"ridge": ridge, "gru": gru, "average": average_predictions(ridge, gru)}


def fit(X, Y, movie, run, start, feature_slices, meta, cfg=GRUConfig(), seeds=(0, 1, 2, 3, 4), alphas=ALPHAS,
        max_inner_folds=5, solver=REFERENCE):
    """Fit the model on all the rows given (pass the training movies only)."""
    if len(feature_slices) != 1 or next(iter(feature_slices.values())) != slice(0, X.shape[1]):
        raise ValueError("the saved model is for one block of features covering all columns")
    Y, movie = np.asarray(Y, np.float64), np.asarray(movie)
    # --- ridge: penalty chosen as in reelmo.baselines._baseline_fold, weights solved in 64-bit
    alpha, _ = select_alpha(X, Y, movie, alphas, solver=solver)
    mu, sd = X.mean(axis=0, dtype=np.float64), X.std(axis=0, dtype=np.float64)
    sd[sd < 1e-12] = 1.0
    intercept = Y.mean(axis=0)
    A = (X.astype(np.float64) - mu) / sd
    coef = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (Y - intercept))
    del A
    # --- GRU: epochs chosen as in reelmo.sequence._sequence_fold, then one network per seed
    curves = []
    for f, (itr, iva) in enumerate(group_folds(movie, max_inner_folds)):
        a, v = np.flatnonzero(itr), np.flatnonzero(iva)
        red = fit_reducer(X[a], feature_slices, cfg.n_components, solver=solver)
        t = train_gru(red.transform(X[a]), Y[a], run_sequences(movie[a], run[a], start[a]), cfg, seed=seeds[0] + f,
                      val=(red.transform(X[v]), Y[v], run_sequences(movie[v], run[v], start[v])))
        curves.append(t.val_curve)
    epochs = int(np.argmin(np.mean(curves, axis=0))) + 1
    reducer = fit_reducer(X, feature_slices, cfg.n_components, solver=solver)
    Z, seqs = reducer.transform(X), run_sequences(movie, run, start)
    nets = [train_gru(Z, Y, seqs, cfg, seed=s, epochs=epochs) for s in seeds]
    meta = dict(meta, format_version=FORMAT_VERSION, ridge_penalty=float(alpha), gru_epochs=epochs,
                gru_seeds=list(seeds), gru_config=asdict(cfg), n_features=int(X.shape[1]),
                n_training_windows=int(len(X)), training_movies=sorted(set(movie.tolist())))
    return WordsModel(meta, mu, sd, coef, intercept, reducer, nets)


def save(model, path):
    (_, mu, sd, W, scale), = model.reducer.parts
    arrays = dict(meta=np.array(json.dumps(model.meta)), ridge_mu=model.ridge_mu, ridge_sd=model.ridge_sd,
                  ridge_coef=model.ridge_coef, ridge_intercept=model.ridge_intercept,
                  reducer_mu=mu, reducer_sd=sd, reducer_w=W, reducer_scale=scale,
                  gru_y_mean=np.stack([t.y_mean for t in model.nets]), gru_y_sd=np.stack([t.y_sd for t in model.nets]))
    for i, t in enumerate(model.nets):
        for k, v in t.model.state_dict().items():
            arrays[f"gru{i}/{k}"] = v.numpy()
    with open(path, "wb") as f:
        np.savez_compressed(f, **arrays)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta["format_version"] != FORMAT_VERSION:
            raise ValueError(f"{path}: format version {meta['format_version']}, this code reads {FORMAT_VERSION}")
        cfg = GRUConfig(**meta["gru_config"])
        reducer = Reducer([(slice(0, meta["n_features"]), z["reducer_mu"], z["reducer_sd"], z["reducer_w"],
                            z["reducer_scale"])])
        nets = []
        for i in range(len(meta["gru_seeds"])):
            net = EmotionGRU(reducer.n_out, len(z["ridge_intercept"]), cfg.hidden, cfg.dropout)
            net.load_state_dict({k.split("/", 1)[1]: torch.from_numpy(z[k]) for k in z.files if k.startswith(f"gru{i}/")})
            nets.append(Trained(net, z["gru_y_mean"][i], z["gru_y_sd"][i]))
        return WordsModel(meta, z["ridge_mu"], z["ridge_sd"], z["ridge_coef"], z["ridge_intercept"], reducer, nets)


def subtitle_windows(cues, vectors, n_seconds, window):
    """(starts, X, speech): back-to-back windows from second 0; a last partial window is dropped.

    X is the mean of the per-second text features over each window (zeros where nobody
    speaks), speech the fraction of seconds of the window with any cue.
    """
    timeline = per_second(cues, vectors, n_seconds)
    starts = np.arange(0, n_seconds - window + 1, window)
    X = np.stack([timeline[s:s + window].mean(axis=0) for s in starts])
    speech = np.array([(np.abs(timeline[s:s + window]).sum(axis=1) > 0).mean() for s in starts])
    return starts, X, speech
