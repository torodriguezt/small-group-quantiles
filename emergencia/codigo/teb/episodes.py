"""Groups, folds of groups and leave-one-out episodes, all in terms of row indices.

Forecast episodes (3 Dec 2026, item 6 of the plan answering the second simulated review). With the --forecast option
of the runners, of the m + 1 rows drawn for an episode the latest in time is the query and the m earlier ones are the
support; the same rule is used to train the heads (episode_index), to tune the black boxes (teb.blackbox.tune), to
calibrate and to test (the harnesses). The rows drawn are those of the exchangeable protocol: only the choice of the
query changes, and no random number is added, so the groups, sizes, rows and calibration halves stay paired with the
main runs. Only the order inside a category changes: the rows of the other categories, from any time, still fit
the backbones and the black boxes, as in the main protocol. The time is a covariate of the data file, named by
--forecast (t in Wages and AU imports, trend in Rossmann); it travels to worker processes in the environment.
"""
from __future__ import annotations

import os

import numpy as np

FORECAST_NAMES = "TEB_FORECAST"          # --forecast NAME [NAME ...]: the time covariate, by its name in the data files
FORECAST_COL = "TEB_FORECAST_COL"        # its column in X for the data file being run (set by use_forecast)


def use_forecast(path):
    """Called by a harness after it loads a data file. With --forecast, puts in TEB_FORECAST_COL the column of X that
    holds the first of the named covariates present in the file (column 0 of X is the intercept) and returns its name;
    without it, clears the variable and returns None."""
    names = [n for n in os.environ.get(FORECAST_NAMES, "").split(",") if n]
    if not names:
        os.environ.pop(FORECAST_COL, None)
        return None
    cols = [str(c) for c in np.load(path, allow_pickle=False)["cols"]]
    hit = [n for n in names if n in cols]
    if not hit:
        raise ValueError(f"--forecast {' '.join(names)}: none is a covariate of {path}. Covariates: {cols}")
    os.environ[FORECAST_COL] = str(1 + cols.index(hit[0]))
    return hit[0]


def forecast_time(X):
    """The time of every row of X when the episodes are forecasts (see use_forecast), else None."""
    col = os.environ.get(FORECAST_COL)
    return None if not col else np.asarray(X, float)[:, int(col)]


def in_time_order(idx, time):
    """The rows drawn for one episode, shape (m + 1,), or for many, shape (E, m + 1), reordered so that the latest in
    `time` comes last: the support is all but the last row, the query the last. Ties keep the order of the draw.
    Uses no random numbers. Returns idx unchanged when time is None."""
    if time is None:
        return idx
    idx = np.asarray(idx)
    return np.take_along_axis(idx, np.argsort(np.asarray(time)[idx], axis=-1, kind="stable"), axis=-1)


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


def episode_index(groups_rows, rng, small_m=(1, 2, 3, 5, 10), loo_other=False, cap=30, max_per_m=None, time=None):
    """Leave-one-out episodes of the given groups: dict m -> (S, q), S of shape (E, m) and q of shape (E,).

    For each m in small_m, every group with at least m + 1 rows contributes one uniformly random (m+1)-subset
    of its rows and the m + 1 leave-one-out episodes inside it. With loo_other=True, a group with n rows
    (n <= cap, n - 1 not in small_m) also contributes its n plain leave-one-out episodes, with m = n - 1.
    With `time` (forecast episodes, see the module docstring), each subset gives one episode instead, whose query is
    its latest row; loo_other is then ignored. The subsets drawn are the same."""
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
            if time is None:
                S, q = loo_index(sub)
            else:
                sub = in_time_order(sub, time)
                S, q = sub[:, :m], sub[:, m]
            add(int(m), S, q)
        if loo_other and time is None and (n - 1) not in small_m and n <= cap:
            S, q = loo_index(I)
            add(n - 1, S, q)
    if max_per_m is not None:
        for m in list(out):
            S, q = out[m]
            if q.size > max_per_m:
                sel = rng.choice(q.size, max_per_m, replace=False)
                out[m] = (S[sel], q[sel])
    return out
