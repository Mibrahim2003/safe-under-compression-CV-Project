"""Metrics, frozen-threshold selection and the paired stratified bootstrap.

Conventions: real = 0, generated = 1; predict generated iff score >= threshold.
Confusion matrices have rows = true and columns = predicted, order [real, generated].
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def confusion(labels, scores, threshold):
    y = np.asarray(labels).astype(int)
    p = (np.asarray(scores, dtype=np.float64) >= threshold).astype(int)
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tp = int(((y == 1) & (p == 1)).sum())
    return tn, fp, fn, tp


def binary_metrics(labels, scores, threshold) -> dict:
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    tn, fp, fn, tp = confusion(y, s, threshold)
    n = tn + fp + fn + tp
    out = dict(n=n, n_real=tn + fp, n_generated=fn + tp, tn=tn, fp=fp, fn=fn, tp=tp,
               accuracy=(tn + tp) / n if n else float("nan"),
               real_fpr=fp / (fp + tn) if (fp + tn) else float("nan"),
               generated_fnr=fn / (fn + tp) if (fn + tp) else float("nan"))
    out["real_recall"] = 1 - out["real_fpr"]
    out["generated_recall"] = 1 - out["generated_fnr"]
    out["balanced_accuracy"] = 0.5 * (out["real_recall"] + out["generated_recall"])
    out["ap"] = float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
    return out


def balanced_accuracy(labels, scores, threshold) -> float:
    return binary_metrics(labels, scores, threshold)["balanced_accuracy"]


def select_threshold(labels, scores) -> dict:
    """Threshold maximizing validation balanced accuracy.

    Candidates: every unique score, the all-negative endpoint (just above the max
    score) and 0.5. Ties: closest to 0.5, then the lower threshold.
    """
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    uniq = np.unique(s)
    all_neg = float(np.nextafter(uniq.max(), np.inf))
    cands = np.unique(np.concatenate([uniq, [all_neg, 0.5]]))
    # vectorised balanced accuracy over all candidate cutoffs
    order = np.argsort(s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    # number of positives / negatives with score >= c
    idx = np.searchsorted(s_sorted, cands, side="left")
    pos_below = np.concatenate([[0], np.cumsum(y_sorted)])[idx]
    neg_below = np.concatenate([[0], np.cumsum(1 - y_sorted)])[idx]
    tpr = (n_pos - pos_below) / n_pos
    tnr = neg_below / n_neg
    bacc = 0.5 * (tpr + tnr)
    best = bacc.max()
    tied = cands[np.isclose(bacc, best, rtol=0, atol=1e-12)]
    dist = np.abs(tied - 0.5)
    tied = tied[np.isclose(dist, dist.min(), rtol=0, atol=0)]
    thr = float(tied.min())
    return dict(threshold=thr, balanced_accuracy=float(best), n_candidates=int(len(cands)),
                n_tied=int(np.isclose(bacc, best, rtol=0, atol=1e-12).sum()),
                all_negative_endpoint=all_neg)


def stratified_bootstrap_indices(labels, n_boot: int, rng: np.random.Generator):
    """(n_boot, n) index draws, resampling within each true-label stratum at its size."""
    y = np.asarray(labels).astype(int)
    idx0, idx1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    d0 = rng.choice(idx0, size=(n_boot, len(idx0)), replace=True)
    d1 = rng.choice(idx1, size=(n_boot, len(idx1)), replace=True)
    return np.concatenate([d0, d1], axis=1)


def percentile_interval(values, lo=2.5, hi=97.5):
    v = np.asarray(values, dtype=np.float64)
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))
