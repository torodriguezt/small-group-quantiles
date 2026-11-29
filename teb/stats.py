"""Losses, conformal offsets and bootstrap over groups."""
from __future__ import annotations

import numpy as np


def check_loss(e, tau):
    """Pinball (check) loss rho_tau(e) = e (tau - 1{e < 0})."""
    e = np.asarray(e, float)
    return e * (tau - (e < 0))


def conformal_offset(scores, tau, finite=False):
    """ceil(tau (K+1))-th smallest of K scores (rank lemma, Lemma A.11 of v0.4).

    If that rank exceeds K the exact offset is +infinity. With finite=True the largest score is returned
    instead, which keeps the pipeline running but voids the guarantee for that cell (the caller should only
    report cells with enough calibration groups: K >= tau / (1 - tau))."""
    s = np.sort(np.asarray(scores, float).ravel())
    K = s.size
    if K == 0:
        return 0.0 if finite else np.inf
    j = int(np.ceil(tau * (K + 1)))
    if j > K:
        return float(s[-1]) if finite else np.inf
    return float(s[max(j, 1) - 1])


def split_adjust(scores, half, tau):
    """Split-conformal adjustment with two halves of groups: each score minus the offset computed on the
    other half. `half` holds 0/1 labels. A prediction covers its response when the adjusted score is <= 0."""
    scores = np.asarray(scores, float)
    half = np.asarray(half)
    adj = np.empty_like(scores)
    for h in (0, 1):
        sel = half == h
        if sel.any():
            adj[sel] = scores[sel] - conformal_offset(scores[~sel], tau, finite=True)
    return adj


def min_calibration_size(tau):
    """Smallest number of calibration scores for which both a tau and a (1 - tau) offset are finite."""
    t = max(tau, 1.0 - tau)
    return int(np.ceil(t / (1.0 - t)))


def boot_groups(stat, G, B=1000, seed=0):
    """Bootstrap over groups. stat(idx) receives an index vector of length G (sampled with replacement) and
    returns a 1-d array; the result has shape (B, len(stat))."""
    rng = np.random.default_rng(seed)
    return np.asarray([np.atleast_1d(stat(rng.integers(0, G, G))) for _ in range(B)], float)


def ci(samples, level=0.95):
    lo, hi = np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
    return lo, hi
