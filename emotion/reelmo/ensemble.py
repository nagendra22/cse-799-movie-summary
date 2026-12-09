"""Ensembles: combining the predictions of models that were each fitted on the training movies.

The equal-weight average has nothing to fit, so averaging held-out predictions keeps them
held out. A weighted average would need its weights learned inside each fold.
"""
import numpy as np


def average_predictions(*preds):
    """Equal-weight average of two or more prediction tables for the same rows and labels."""
    if len(preds) < 2:
        raise ValueError("an ensemble needs at least 2 sets of predictions")
    preds = [np.asarray(p, np.float64) for p in preds]
    if any(p.shape != preds[0].shape for p in preds):
        raise ValueError(f"predictions differ in shape: {[p.shape for p in preds]}")
    if not all(np.isfinite(p).all() for p in preds):
        raise ValueError("predictions contain NaN or infinite values")
    return np.mean(preds, axis=0)
