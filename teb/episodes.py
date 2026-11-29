"""Groups, folds of groups and leave-one-out episodes, all in terms of row indices."""
from __future__ import annotations

import numpy as np


def group_rows(gid):
    """Returns (labels, rows): the sorted distinct group labels and, for each, the array of its row indices."""
    gid = np.asarray(gid)
    order = np.argsort(gid, kind="stable")
    labels, start, cnt = np.unique(gid[order], return_index=True, return_counts=True)
    return labels, [order[s:s + c] for s, c in zip(start, cnt)]


def fold_setup(rows_all, seed, V, cap):
    """Folds of groups and the rows used for fitting (at most `cap` random rows per group).

    The same (seed, V, cap) gives the same folds and the same capped rows in every script, so results of
    different scripts are paired."""
    rng = np.random.default_rng([int(seed), 20261129])
    G = len(rows_all)
    fold = rng.permutation(G) % V
    capped = [r if r.size <= cap else rng.choice(r, cap, replace=False) for r in rows_all]
    return fold, capped


def loo_index(sub):
    """sub: (B, k) row indices. Returns supports (B*k, k-1) and queries (B*k,): row (g, i) holds the rows of
    group g without its i-th one, and that i-th row as the query."""
    sub = np.asarray(sub)
    B, k = sub.shape
    keep = np.array([[j for j in range(k) if j != i] for i in range(k)], dtype=int)
    return sub[:, keep].reshape(B * k, k - 1), sub.reshape(B * k)


def episode_index(groups_rows, rng, small_m=(1, 2, 3, 5, 10), loo_other=False, cap=30, max_per_m=None):
    """Leave-one-out episodes of the given groups: dict m -> (S, q), S of shape (E, m) and q of shape (E,).

    For each m in small_m, every group with at least m + 1 rows contributes one uniformly random (m+1)-subset
    of its rows and the m + 1 leave-one-out episodes inside it. With loo_other=True, a group with n rows
    (n <= cap, n - 1 not in small_m) also contributes its n plain leave-one-out episodes, with m = n - 1."""
    by_n = {}
    for rows in groups_rows:
        rows = np.asarray(rows)
        if rows.size >= 2:
            by_n.setdefault(int(rows.size), []).append(rows)
    out = {}

    def add(m, S, q):
        if m in out:
            out[m] = (np.concatenate([out[m][0], S]), np.concatenate([out[m][1], q]))
        else:
            out[m] = (S, q)

    for n in sorted(by_n):
        I = np.stack(by_n[n])                                   # (G_n, n)
        for m in small_m:
            if n < m + 1:
                continue
            if n == m + 1:
                sub = I
            else:
                pick = np.argsort(rng.random(I.shape), axis=1)[:, :m + 1]
                sub = np.take_along_axis(I, pick, axis=1)
            S, q = loo_index(sub)
            add(int(m), S, q)
        if loo_other and (n - 1) not in small_m and n <= cap:
            S, q = loo_index(I)
            add(n - 1, S, q)
    if max_per_m is not None:
        for m in list(out):
            S, q = out[m]
            if q.size > max_per_m:
                sel = rng.choice(q.size, max_per_m, replace=False)
                out[m] = (S[sel], q[sel])
    return out
