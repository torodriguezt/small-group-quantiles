"""Unit checks of the new implementation against quadrature, finite differences and the audited code."""
import sys
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

sys.path.insert(0, "/home/claude/teb_v04/code")
sys.path.insert(0, "/home/claude/checks")
from teb.core import (Groups, _pieces, eb_objective, expected_check_new, loo_residuals, posterior,
                      check_loss, select_c_delta)
from teb.baselines import lmm_fit, qr_fit
from teb_exact import post_batch  # audited implementation from the review

rng = np.random.default_rng(3)

# 1. posterior vs audited implementation
err = 0
for _ in range(200):
    n = rng.integers(1, 9)
    tau = rng.choice([0.05, 0.1, 0.5, 0.9, 0.95])
    sigma, s = np.exp(rng.uniform(-1.5, 1.5, 2))
    R = rng.normal(0, 1.5, (4, n))
    a = posterior(R, tau, sigma, s * s)
    b = post_batch(R, tau, sigma, s)
    err = max(err, *[np.max(np.abs(a[k] - b[k])) for k in ("M", "var", "ES", "logL", "mode")])
print("1. max diff vs audited implementation:", err)

# 2. gradient of the EB objective
N, G = 300, 80
gid = rng.integers(0, G, N)
X = np.column_stack([np.ones(N), rng.uniform(0, 2, N)])
y = 1 + 2 * X[:, 1] + rng.normal(0, 1, G)[gid] + rng.normal(0, 1, N)
groups = Groups(gid)
th = np.array([1.2, 1.8, np.log(0.4), np.log(0.8)])
f0, g0 = eb_objective(th, y, X, groups, 0.9)
gn = np.zeros_like(th)
for j in range(th.size):
    e = np.zeros_like(th); e[j] = 1e-6
    gn[j] = (eb_objective(th + e, y, X, groups, 0.9)[0] - eb_objective(th - e, y, X, groups, 0.9)[0]) / 2e-6
print("2. max |analytic - numerical gradient|:", np.max(np.abs(g0 - gn)), " (grad scale", np.max(np.abs(gn)), ")")

# 3. posterior-expected check loss of a new residual (SafeBayes ingredient) vs quadrature
err = 0
for _ in range(100):
    n = rng.integers(1, 6)
    tau = rng.choice([0.1, 0.5, 0.9])
    sigma, s = np.exp(rng.uniform(-1, 1, 2))
    r = np.sort(rng.normal(0, 1.5, n))
    rnew = rng.normal(0, 1.5)
    P = _pieces(r[None, :], tau, sigma, s * s)
    ex = expected_check_new(P, np.array([rnew]), tau)[0]
    f = lambda u: np.exp(-np.sum(check_loss(r - u, tau)) / sigma) * norm.pdf(u, 0, s)
    lo, hi = min(r.min(), rnew, 0) - 12 * s, max(r.max(), rnew, 0) + 12 * s
    pts = sorted(list(r) + [rnew])
    Z = quad(f, lo, hi, points=pts, limit=400)[0]
    num = quad(lambda u: check_loss(rnew - u, tau) * f(u), lo, hi, points=pts, limit=400)[0] / Z
    err = max(err, abs(ex - num))
print("3. max |closed form - quadrature| for E_post[rho(r_new - u)]:", err)

# 4. LOO residuals: direct recomputation for one group
r = y - X @ np.array([1.0, 2.0])
e, m, rows = loo_residuals(r, groups, 0.9, 0.5, 1.0, rows_out=True)
g0_ = gid[rows[0]]
memb = np.where(gid == g0_)[0]
i = rows[0]
others = r[[j for j in memb if j != i]]
direct = r[i] - posterior(others[None, :], 0.9, 0.5, 1.0)["M"][0]
print("4. LOO residual direct vs vectorized:", abs(direct - e[0]))

# 5. Gaussian LMM vs brute-force likelihood on a grid; QR vs check-loss optimality
lf = lmm_fit(y, X, gid)
def nll(beta, sig2e, s2):
    tot = 0
    for g in np.unique(gid):
        ix = gid == g
        n = ix.sum()
        V = sig2e * np.eye(n) + s2 * np.ones((n, n))
        rr = y[ix] - X[ix] @ beta
        tot += 0.5 * (np.linalg.slogdet(V)[1] + rr @ np.linalg.solve(V, rr))
    return tot
base = nll(lf["beta"], lf["sig2e"], lf["s2"])
worse = min(nll(lf["beta"] + rng.normal(0, 0.02, 2), lf["sig2e"] * np.exp(rng.normal(0, 0.05)),
                lf["s2"] * np.exp(rng.normal(0, 0.05))) for _ in range(30))
print("5. LMM: nll at fit", round(base, 4), "<= best of 30 perturbations", round(worse, 4), base <= worse + 1e-8)
b = qr_fit(X, y, 0.9)
L = lambda bb: np.sum(check_loss(y - X @ bb, 0.9))
print("   QR: optimal vs 30 perturbations:", all(L(b) <= L(b + rng.normal(0, 0.01, 2)) + 1e-9 for _ in range(30)))
