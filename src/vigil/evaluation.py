"""Metric helpers for evaluation: ranking metrics and the FPR-based operating point.

A threshold always means "flag every row with score >= t".
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

NAN = float("nan")


@dataclass(frozen=True)
class OperatingPoint:
    threshold: float
    recall: float
    precision: float
    fpr: float
    n_flagged: int

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def point_at_threshold(y: np.ndarray, s: np.ndarray, t: float) -> OperatingPoint:
    """Recall, precision and FPR when flagging every row with score >= t.

    Undefined values (no positives, no negatives, nothing flagged) are NaN.
    """
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    flagged = s >= t
    tp = int(np.sum(flagged & y))
    fp = int(np.sum(flagged & ~y))
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    n_flagged = int(flagged.sum())
    return OperatingPoint(
        threshold=float(t),
        recall=tp / n_pos if n_pos else NAN,
        precision=tp / n_flagged if n_flagged else NAN,
        fpr=fp / n_neg if n_neg else NAN,
        n_flagged=n_flagged,
    )


def threshold_at_fpr(y: np.ndarray, s: np.ndarray, max_fpr: float = 0.01) -> OperatingPoint:
    """Lowest score threshold t (one of the observed scores) with FPR(score >= t) <= max_fpr.

    Ties are handled by construction: t flags every row whose score is >= t, so tied
    negatives are counted together. If no observed score satisfies the bound (the top
    score already flags too many negatives), t is set just above the maximum score and
    nothing is flagged. With no negatives at all the FPR is undefined; t is then the
    lowest score (flag everything) and fpr is NaN.
    """
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    if s.size == 0:
        return OperatingPoint(NAN, NAN, NAN, NAN, 0)
    neg = np.sort(s[~y])
    uniq = np.unique(s)  # ascending
    if neg.size == 0:
        return point_at_threshold(y, s, float(uniq[0]))
    # Number of negatives with score >= u, for each candidate u. Non-increasing in u.
    n_neg_ge = neg.size - np.searchsorted(neg, uniq, side="left")
    ok = n_neg_ge / neg.size <= max_fpr
    if ok.any():
        t = float(uniq[np.argmax(ok)])  # first (lowest) candidate that satisfies the bound
    else:
        t = float(np.nextafter(uniq[-1], math.inf))
    return point_at_threshold(y, s, t)


def score_metrics(y: np.ndarray, s: np.ndarray, max_fpr: float = 0.01) -> dict[str, float]:
    """PR-AUC, ROC-AUC, Brier and the operating point at ``max_fpr`` (fitted on this data)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    two_classes = 0 < y.sum() < y.size
    op = threshold_at_fpr(y, s, max_fpr)
    return {
        "pr_auc": float(average_precision_score(y, s)) if y.sum() else NAN,
        "roc_auc": float(roc_auc_score(y, s)) if two_classes else NAN,
        "brier": float(brier_score_loss(y, s, labels=[0, 1])),
        "recall_at_fpr": op.recall,
        "precision_at_fpr": op.precision,
        "fpr_at_threshold": op.fpr,
        "threshold_at_fpr": op.threshold,
    }


def mean_std(values: list[float] | np.ndarray) -> dict[str, float]:
    """Mean and sample std (ddof=1), ignoring NaN."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": NAN, "std": NAN, "n": 0}
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(np.mean(arr)), "std": std, "n": int(arr.size)}
