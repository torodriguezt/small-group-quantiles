"""Few-shot quantile rules for grouped data: shared tools for the exploration scripts.

The ALD-Gaussian posterior mean M(r; sigma, s2) is used as a three-parameter FAMILY of few-shot rules
    g(r_1..r_m) = b + M(r - b; s/kappa, s^2)
whose hyperparameters (b, s, kappa) are chosen per group-size class by leave-one-out pinball risk ("episodic"
training) instead of marginal likelihood. sigma -> 0 gives the order statistic; s -> infinity with kappa fixed
gives linear shrinkage of the group mean (BLUP); in between the rule is a hockey stick.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from teb.core import posterior

CLASSES = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 10 ** 9))


def class_of(m):
    for j, (lo, hi) in enumerate(CLASSES):
        if lo <= m <= hi:
            return j
    return -1


def check(e, tau):
    e = np.asarray(e, float)
    return e * (tau - (e < 0))


def post_mean(R, tau, sigma, s2, max_elems=3_000_000):
    R = np.atleast_2d(np.asarray(R, float))
    if R.shape[1] == 0:
        return np.zeros(R.shape[0])
    out = np.empty(R.shape[0])
    step = max(1, max_elems // (R.shape[1] + 1))
    for i in range(0, R.shape[0], step):
        out[i:i + step] = posterior(R[i:i + step], tau, sigma, s2)["M"]
    return out


def post_mode(R, tau, sigma, s2):
    R = np.atleast_2d(np.asarray(R, float))
    n = R.shape[1]
    mu = (s2 / sigma) * (n * tau - np.arange(n + 1))
    return np.median(np.concatenate([R, np.broadcast_to(mu, (R.shape[0], n + 1))], axis=1), axis=1)


def qr_smooth(F, y, tau, eps_rel=0.02, maxiter=4000):
    """Linear quantile regression with a smoothed check loss, rho(e) = tau*e + eps*softplus(-e/eps)."""
    F = np.asarray(F, float)
    y = np.asarray(y, float)
    sd = F.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = F / sd
    eps = eps_rel * (np.quantile(y, 0.75) - np.quantile(y, 0.25) + 1e-12)

    def f(b):
        e = y - Z @ b
        z = -e / eps
        sp = np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z)))
        return np.mean(tau * e + eps * sp), -(Z.T @ (tau - expit(z))) / e.size

    x0 = np.linalg.lstsq(Z, y, rcond=None)[0]
    res = minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, gtol=1e-7, ftol=1e-12))
    return res.x / sd


def conformal_offset(scores, tau):
    s = np.sort(np.asarray(scores, float).ravel())
    K = s.size
    j = int(np.ceil(tau * (K + 1)))
    return np.inf if j > K else float(s[j - 1])


def loo2(R):
    """(B, n) -> supports (B*n, n-1) and queries (B*n,)."""
    B, n = R.shape
    keep = np.array([[j for j in range(n) if j != i] for i in range(n)])
    return R[:, keep].reshape(B * n, n - 1), R.reshape(B * n)


def episodes(r, groups_rows, rng, small_m=(1, 2, 3, 5, 10), cap=30, max_per_m=None):
    """Leave-one-out episodes on the fit folds. groups_rows: list of row-index arrays (one per group).
    For m in small_m, every group with >= m+1 rows gives one random (m+1)-subset and its m+1 LOO episodes;
    groups with n rows (n-1 not in small_m, n <= cap) give their n LOO episodes with m = n-1.
    Returns dict m -> (supports (E, m), queries (E,))."""
    by_n = {}
    for rows in groups_rows:
        by_n.setdefault(len(rows), []).append(rows)
    out = {}

    def add(m, S, q):
        if m in out:
            out[m] = (np.concatenate([out[m][0], S]), np.concatenate([out[m][1], q]))
        else:
            out[m] = (S, q)

    for n, lst in by_n.items():
        if n < 2:
            continue
        I = np.stack(lst)                                     # (G_n, n)
        for m in small_m:
            if n >= m + 1:
                if n == m + 1:
                    sub = I
                else:
                    pick = np.argsort(rng.random(I.shape), axis=1)[:, :m + 1]
                    sub = np.take_along_axis(I, pick, axis=1)
                S, q = loo2(r[sub])
                add(m, S, q)
        if (n - 1) not in small_m and n <= cap:
            S, q = loo2(r[I])
            add(n - 1, S, q)
    if max_per_m is not None:
        for m, (S, q) in list(out.items()):
            if q.size > max_per_m:
                sel = rng.choice(q.size, max_per_m, replace=False)
                out[m] = (S[sel], q[sel])
    return out


# ------------------------------------------------------------------------------------------ the rule family
def rule(R, tau, theta, scale):
    """Centered member of the family: b + M(r - b; s/kappa, s^2) - M(0_m; s/kappa, s^2), with
    theta = (b, log s, log kappa) in units of `scale`. Subtracting the value at a support equal to b removes the
    constant s*m0(kappa, m) that diverges in the linear limit s -> infinity, so the limit is exactly
    b + lambda_m(kappa) * mean(r - b)."""
    b, ls, lk = theta
    s = np.exp(ls) * scale
    sigma = s / np.exp(lk)
    R = np.atleast_2d(R)
    zero = post_mean(np.zeros((1, R.shape[1])), tau, sigma, s * s)[0]
    return b * scale + post_mean(R - b * scale, tau, sigma, s * s) - zero


GRID_LS = (-1.0, 0.0, 1.0, 2.5, 5.0)
GRID_LK = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5)


def fit_family(ep_by_m, ms, tau, scale, starts=(), maxiter=70):
    """Choose (b, log s, log kappa) for one size class by LOO pinball risk with a free offset:
    coarse grid over (log s, log kappa) at b = 0, then Nelder-Mead from the two best grid points and from `starts`."""
    data = [ep_by_m[m] for m in ms if m in ep_by_m]
    if not data:
        return None

    def obj(theta):
        if not (-3.0 < theta[1] < 6.0 and -5.0 < theta[2] < 5.0 and abs(theta[0]) < 10):
            return 1e9
        e = np.concatenate([q - rule(S, tau, theta, scale) for S, q in data])
        return float(np.mean(check(e - np.quantile(e, tau), tau)))

    grid = sorted((obj((0.0, a, k)), a, k) for a in GRID_LS for k in GRID_LK)
    cands = [(0.0, a, k) for _, a, k in grid[:2]] + [tuple(s) for s in starts]
    best = (grid[0][0], np.array([0.0, grid[0][1], grid[0][2]]))
    for st in cands:
        res = minimize(obj, np.asarray(st, float), method="Nelder-Mead", options=dict(xatol=5e-3, fatol=1e-8, maxiter=maxiter))
        if res.fun < best[0]:
            best = (float(res.fun), res.x.copy())
    e = np.concatenate([q - rule(S, tau, best[1], scale) for S, q in data])
    return dict(theta=best[1], loss=best[0], delta=float(np.quantile(e, tau)), n_ep=int(sum(q.size for _, q in data)))


def default_starts(scale, sigma_eb=None, s2_eb=None, c=1.0):
    """The TEB member (EB scales, temperature c) as a start, so the trained rule can only improve on it in-sample."""
    if sigma_eb is None:
        return []
    s = np.sqrt(s2_eb)
    return [(0.0, float(np.clip(np.log(s / scale), -2.9, 5.9)), float(np.clip(np.log(s / (c * sigma_eb)), -4.9, 4.9)))]
