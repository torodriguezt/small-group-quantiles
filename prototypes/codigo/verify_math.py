"""Independent numerical verification of the main statements of v0.4/main.tex.
Own implementation (numpy/scipy only); nothing imported from the project's code.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_ndtr, logsumexp
from scipy.stats import norm

rng = np.random.default_rng(12345)


def rho(z, tau):
    z = np.asarray(z, float)
    return z * (tau - (z < 0))


def log_diff_cdf(b, a):
    """log(Phi(b) - Phi(a)), a <= b."""
    out = np.empty_like(a)
    for i, (ai, bi) in enumerate(zip(a, b)):
        if ai > 0:                       # use upper tails
            ai, bi = -bi, -ai
        lb, la = log_ndtr(bi), log_ndtr(ai)
        out[i] = lb + np.log1p(-np.exp(la - lb)) if np.isfinite(la) else lb
    return out


def exact(r, tau, sigma, s2):
    """Prop. 3.1: logL, posterior mean, E u^2, E S, mode (median formula)."""
    r = np.sort(np.asarray(r, float))
    n, s, h = r.size, np.sqrt(s2), s2 / sigma
    k = np.arange(n + 1)
    mu = h * (n * tau - k)
    lo, hi = np.r_[-np.inf, r], np.r_[r, np.inf]
    S0 = tau * r.sum() - np.r_[0.0, np.cumsum(r)]
    za, zb = (lo - mu) / s, (hi - mu) / s
    ld = log_diff_cdf(zb, za)
    logw = mu ** 2 / (2 * s2) - S0 / sigma + ld
    lse = logsumexp(logw)
    w = np.exp(logw - lse)
    with np.errstate(invalid="ignore", over="ignore"):
        pa = np.where(np.isfinite(za), np.exp(norm.logpdf(za) - ld), 0.0)
        pb = np.where(np.isfinite(zb), np.exp(norm.logpdf(zb) - ld), 0.0)
        zapa = np.where(np.isfinite(za), za * pa, 0.0)
        zbpb = np.where(np.isfinite(zb), zb * pb, 0.0)
    m_k = mu + s * (pa - pb)
    v_k = s2 * (1 + zapa - zbpb - (pa - pb) ** 2)
    M = np.sum(w * m_k)
    Eu2 = np.sum(w * (v_k + m_k ** 2))
    ES = np.sum(w * ((k - tau * n) * m_k + S0))
    mode = np.sort(np.r_[r, mu])[n]
    return dict(logL=n * np.log(tau * (1 - tau) / sigma) + lse, M=M, Eu2=Eu2, var=Eu2 - M ** 2, ES=ES,
                mode=mode, w=w, mu=mu)


def quad_post(r, tau, sigma, s2, fun=None):
    """Posterior expectations by adaptive quadrature (independent of the closed form)."""
    r = np.asarray(r, float)
    s = np.sqrt(s2)
    V = lambda u: np.sum(rho(r - u, tau)) / sigma + u * u / (2 * s2)
    lo, hi = min(r.min(), 0) - 12 * s, max(r.max(), 0) + 12 * s
    um = minimize_scalar(V, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13}).x
    V0 = V(um)
    f = lambda u: np.exp(-(V(u) - V0))
    pts = sorted(set(np.r_[r, um].tolist()))
    kw = dict(points=pts, limit=800, epsabs=0, epsrel=1e-12)
    Z = quad(f, lo, hi, **kw)[0]
    E = lambda g: quad(lambda u: g(u) * f(u), lo, hi, **kw)[0] / Z
    out = dict(M=E(lambda u: u), Eu2=E(lambda u: u * u), ES=E(lambda u: np.sum(rho(r - u, tau))),
               EV=E(V), minV=V0, mode=um,
               logL=r.size * np.log(tau * (1 - tau) / sigma) + np.log(Z) - V0 - 0.5 * np.log(2 * np.pi * s2),
               dens=lambda u: f(u) / Z, Z=Z)
    out["p"] = np.array([quad(f, ri, hi, **kw)[0] / Z for ri in r])
    return out


print("=" * 90)
print("A. Prop 3.1 (closed form) vs quadrature; Lemma A.1 (mode = median of 2n+1 numbers)")
worst = dict(logL=0, M=0, Eu2=0, ES=0, mode=0)
for _ in range(400):
    n = int(rng.integers(1, 8))
    tau = float(rng.choice([0.05, 0.1, 0.3, 0.5, 0.9, 0.95, 0.99]))
    s2 = float(np.exp(rng.uniform(-2, 1.5)))
    sigma = float(np.exp(rng.uniform(-3.5, 1)))
    r = rng.normal(0, 1.2, n)
    a, q = exact(r, tau, sigma, s2), quad_post(r, tau, sigma, s2)
    for key in worst:
        worst[key] = max(worst[key], abs(a[key] - q[key]) / max(1, abs(q[key])))
print("   max relative error:", {k: f"{v:.1e}" for k, v in worst.items()})

print("=" * 90)
print("B. Prop 3.2(ii): mode = r_(k) iff -a+ h <= r_(k) <= a- h ; Prop 3.4: n=1 mode = clip(r,-(1-tau)h,tau h)")
bad = 0
for _ in range(20000):
    n = int(rng.integers(1, 8)); tau = float(rng.uniform(0.02, 0.98))
    if abs(tau * n - round(tau * n)) < 1e-9:
        continue
    s2 = float(np.exp(rng.uniform(-2, 1.5))); sigma = float(np.exp(rng.uniform(-3.5, 1)))
    r = np.sort(rng.normal(0, 1.2, n)); h = s2 / sigma
    k = int(np.ceil(tau * n)); ap, am = k - tau * n, tau * n - k + 1
    mode = np.sort(np.r_[r, h * (n * tau - np.arange(n + 1))])[n]
    cond = (-ap * h <= r[k - 1] <= am * h)
    bad += (cond != (mode == r[k - 1]))
    if n == 1:
        bad += abs(mode - min(max(r[0], -(1 - tau) * h), tau * h)) > 1e-12
print("   violations:", bad)

print("=" * 90)
print("C. Prop 3.2(iii): dM/dr_i > 0 and sum_i dM/dr_i = 1 - Var/s2 (central differences)")
worst, minder = 0, np.inf
for _ in range(300):
    n = int(rng.integers(1, 7)); tau = float(rng.choice([0.1, 0.5, 0.9, 0.95]))
    s2 = float(np.exp(rng.uniform(-1.5, 1))); sigma = float(np.exp(rng.uniform(-2, 0.5)))
    r = rng.normal(0, 1, n)
    a = exact(r, tau, sigma, s2)
    g = np.zeros(n)
    for i in range(n):
        e = np.zeros(n); e[i] = 1e-5
        g[i] = (exact(r + e, tau, sigma, s2)["M"] - exact(r - e, tau, sigma, s2)["M"]) / 2e-5
    worst = max(worst, abs(g.sum() - (1 - a["var"] / s2)))
    minder = min(minder, g.min())
print(f"   max |sum dM/dr - (1 - Var/s2)| = {worst:.1e};  min partial derivative = {minder:.2e}")

print("=" * 90)
print("D. Lemma A.2(iii): Hessian of log L in f: formula vs finite differences; negative definite")
worst, maxeig = 0, -np.inf
for _ in range(120):
    n = int(rng.integers(2, 6)); tau = float(rng.choice([0.1, 0.5, 0.9, 0.95]))
    s2 = float(np.exp(rng.uniform(-1, 1))); sigma = float(np.exp(rng.uniform(-1.5, 0.5)))
    y = rng.normal(0, 1, n)
    ll = lambda f: exact(y - f, tau, sigma, s2)["logL"]
    q = quad_post(y, tau, sigma, s2)
    p = q["p"]; pdens = np.array([q["dens"](ri) for ri in y])
    H = (np.minimum.outer(p, p) - np.outer(p, p)) / sigma ** 2 - np.diag(pdens) / sigma
    Hn = np.zeros((n, n)); eps = 1e-4
    for i in range(n):
        for j in range(n):
            ei = np.zeros(n); ej = np.zeros(n); ei[i] = eps; ej[j] = eps
            Hn[i, j] = (ll(ei + ej) - ll(ei - ej) - ll(-ei + ej) + ll(-ei - ej)) / (4 * eps ** 2)
    worst = max(worst, np.max(np.abs(H - Hn)) / max(1, np.max(np.abs(H))))
    maxeig = max(maxeig, np.linalg.eigvalsh(H).max())
print(f"   max relative error of the Hessian formula = {worst:.1e};  largest eigenvalue seen = {maxeig:.2e} (<0)")

print("=" * 90)
print("E. Lemma A.4 (E V <= min V + 1) and Lemma A.5(ii) (|M - mode| <= s sqrt(2/pi), Var <= s2)")
gap, gap2, gap3 = -np.inf, -np.inf, -np.inf
for _ in range(400):
    n = int(rng.integers(1, 8)); tau = float(rng.choice([0.05, 0.5, 0.9, 0.99]))
    s2 = float(np.exp(rng.uniform(-2, 1.5))); sigma = float(np.exp(rng.uniform(-3, 1)))
    r = rng.normal(0, 1.5, n)
    q = quad_post(r, tau, sigma, s2)
    gap = max(gap, q["EV"] - q["minV"] - 1)
    gap2 = max(gap2, abs(q["M"] - q["mode"]) - np.sqrt(s2 * 2 / np.pi))
    gap3 = max(gap3, (q["Eu2"] - q["M"] ** 2) - s2)
print(f"   max (E V - min V - 1) = {gap:.3e} (<=0);  max(|M-mode| - s sqrt(2/pi)) = {gap2:.3e} (<=0);"
      f"  max(Var - s2) = {gap3:.3e} (<=0)")

print("=" * 90)
print("F. Thm 3.6(c): tau -> 1, sigma = zeta (1 - tau):  M -> T_zeta(r_(n)) = E[U | U > r_(n)], U ~ N(-s2 n/zeta, s2)")
def T(x, zeta, n, s2):
    s = np.sqrt(s2); m = -s2 * n / zeta; z = (x - m) / s
    return m + s * np.exp(norm.logpdf(z) - norm.logsf(z))
for n, zeta, s2 in [(1, 0.5, 1.0), (3, 0.3, 0.6), (5, 1.0, 2.0)]:
    r = rng.normal(0, 1, n)
    row = []
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        row.append(exact(r, 1 - eps, zeta * eps, s2)["M"] - T(r.max(), zeta, n, s2))
    print(f"   n={n} zeta={zeta}: M - T_zeta(r_(n)) for 1-tau = 1e-1..1e-4:", " ".join(f"{v:+.2e}" for v in row))
# zeta = 0 branch: sigma = (1-tau)^2
r = rng.normal(0, 1, 3)
print("   zeta=0 (sigma=(1-tau)^2): M - r_(n):", " ".join(f"{exact(r, 1 - e, e * e, 1.0)['M'] - r.max():+.2e}" for e in (1e-1, 1e-2, 1e-3)))

print("=" * 90)
print("G. Prop A.9: M(sigma) = r_(k) + sigma(1/a+ - 1/a-) - sigma^2 r_(k)/s2 (1/a-^2 + 1/a+^2) + O(sigma^3)")
for n, tau in [(1, 0.95), (3, 0.9), (4, 0.3), (7, 0.95)]:
    r = np.sort(rng.normal(0, 1, n)); s2 = 0.8
    k = int(np.ceil(tau * n)); ap, am = k - tau * n, tau * n - k + 1
    row = []
    for sg in (2e-2, 1e-2, 5e-3, 2.5e-3):
        approx = r[k - 1] + sg * (1 / ap - 1 / am) - sg ** 2 * r[k - 1] / s2 * (1 / am ** 2 + 1 / ap ** 2)
        row.append((exact(r, tau, sg, s2)["M"] - approx) / sg ** 3)
    print(f"   n={n} tau={tau}: remainder / sigma^3 =", " ".join(f"{v:+.3e}" for v in row), " (should stay bounded)")

print("=" * 90)
print("H. Lemma A.16: monotone and 1-Lipschitz in sup norm (posterior mean and mode)")
worstM, worstmode, mono = -np.inf, -np.inf, 0
for _ in range(20000):
    n = int(rng.integers(1, 7)); tau = float(rng.uniform(0.03, 0.97))
    s2 = float(np.exp(rng.uniform(-2, 1.5))); sigma = float(np.exp(rng.uniform(-3, 1)))
    r = rng.normal(0, 1.2, n); d = rng.normal(0, 0.5, n) * rng.choice([1e-2, 0.3, 2.0])
    a, b = exact(r, tau, sigma, s2), exact(r + d, tau, sigma, s2)
    worstM = max(worstM, abs(a["M"] - b["M"]) - np.max(np.abs(d)))
    worstmode = max(worstmode, abs(a["mode"] - b["mode"]) - np.max(np.abs(d)))
    c = exact(r + np.abs(d), tau, sigma, s2)
    mono += (c["M"] < a["M"] - 1e-10) + (c["mode"] < a["mode"] - 1e-12)
print(f"   max(|dM| - ||dr||_inf) = {worstM:.2e} (<=0); same for mode = {worstmode:.2e}; monotonicity violations = {mono}")

print("=" * 90)
print("J. Thm 3.6(a)-(b) at a stationary point of sum_g log L_g in (sigma, s2), beta fixed")
def eb_scale(groups, tau):
    def nll(th):
        sg, s2 = np.exp(th)
        return -sum(exact(r, tau, sg, s2)["logL"] for r in groups)
    best = None
    for st in ([-1.0, -0.5], [-2.5, 0.0], [0.0, -1.5]):
        res = minimize(nll, st, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-11, maxiter=4000))
        if best is None or res.fun < best.fun:
            best = res
    return np.exp(best.x)
for tau, regime in [(0.95, "paper"), (0.95, "airbnb"), (0.5, "airbnb"), (0.05, "airbnb")]:
    sizes, probs, G = ((1, 2, 3, 5, 10), (.3, .3, .2, .1, .1), 400) if regime == "paper" else ((1, 2, 3, 5), (.87, .07, .04, .02), 1500)
    ns = rng.choice(sizes, G, p=probs)
    q_tau = norm.ppf(tau)
    groups = [rng.normal(0, 1) + rng.normal(0, 1, n) - q_tau * np.sqrt(2) * 0 - q_tau for n in ns]   # residuals around a tau-quantile fit
    sg, s2 = eb_scale(groups, tau)
    N = int(ns.sum())
    ES = sum(exact(r, tau, sg, s2)["ES"] for r in groups) / N
    Eu2 = sum(exact(r, tau, sg, s2)["Eu2"] for r in groups) / G
    def bound(nu):
        kap = 1 - G / (2 * N) * (1 + np.sum(nu ** 2) / (G * s2))
        rhs = sum(np.sum(rho(r - v, tau)) for r, v in zip(groups, nu)) / N
        return kap, (rhs / kap if kap > 0 else np.inf), rhs
    k0, b0, _ = bound(np.zeros(G))
    kp, bp, _ = bound(np.array([max(r.max(), 0) for r in groups]))
    km, bm, _ = bound(np.array([min(r.min(), 0) for r in groups]))
    viol = 0
    for _ in range(200):
        nu = rng.normal(0, rng.choice([0.05, 0.3, 1.0]), G)
        kap, _, rhs = bound(nu)
        viol += sg * kap > rhs * (1 + 1e-6)
    print(f"   tau={tau} {regime:6s} G/N={G / N:.2f}: sigma_hat={sg:.4f} (a) mean E_g S={ES:.4f} | s2_hat={s2:.4f} mean E_g u^2={Eu2:.4f} | "
          f"kappa(0)={k0:.2f} bound={b0:.4f} | kappa(m+)={kp:.2f} bound={bp:.4f} | kappa(m-)={km:.2f} bound={bm:.4f} | random-nu violations={viol}")
