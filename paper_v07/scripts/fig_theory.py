"""Theory-only figures and numbers of the v0.5 draft. Needs numpy, scipy and matplotlib; no experiment is involved.

  python scripts/fig_theory.py            # writes figures/fig_family.pdf and tables/tab_gmm.tex

  fig_family.pdf   (a), (b) members of the family for one support observation (tau = 0.95 and 0.5): from the
                   order statistic to the shrunken mean; (c) the shrinkage weight lambda as a function of n*kappa
  tab_gmm.tex      Gaussian mixed model with variance ratio 1: m-shot pinball risk, relative to the oracle that
                   knows the group effect, of the pooled predictor, the Bayes rule, the best order statistic and
                   the order statistic r_(ceil(tau m)), each with its best offset (exact, by quadrature)

The posterior mean is evaluated with the closed form of Proposition "Exact posterior" in log space; the function
`post_mean` below was checked against direct quadrature (agreement to 1e-9) on 29 Nov 2026.
"""
import os

import numpy as np
from scipy.integrate import quad
from scipy.special import comb, logsumexp
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def log_diff_cdf(a, b):
    """log(Phi(b) - Phi(a)) for a < b, stable in both tails."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.empty_like(a)
    pos = a > 0
    la, lb = norm.logsf(a[pos]), norm.logsf(b[pos])
    out[pos] = la + np.log1p(-np.exp(lb - la))
    la, lb = norm.logcdf(a[~pos]), norm.logcdf(b[~pos])
    out[~pos] = lb + np.log1p(-np.exp(la - lb))
    return out


def post_mean(r, tau, sigma, s2):
    """Exact posterior mean of u ~ N(0, s2) given residuals r under the asymmetric Laplace likelihood."""
    r = np.sort(np.atleast_1d(np.asarray(r, float)))
    n, s, h = r.size, np.sqrt(s2), s2 / sigma
    k = np.arange(n + 1)
    mu = h * (n * tau - k)
    S0 = tau * r.sum() - np.concatenate([[0.0], np.cumsum(r)])
    lo, hi = np.concatenate([[-np.inf], r]), np.concatenate([r, [np.inf]])
    zl, zh = (lo - mu) / s, (hi - mu) / s
    lpr = log_diff_cdf(zl, zh)
    logw = mu ** 2 / (2 * s2) - S0 / sigma + lpr
    w = np.exp(logw - logsumexp(logw))
    with np.errstate(over="ignore", invalid="ignore"):
        tm = mu + s * (np.exp(norm.logpdf(zl) - lpr) - np.exp(norm.logpdf(zh) - lpr))
    tm = np.where(w > 0, tm, 0.0)               # tied residuals leave empty intervals, which carry no mass
    return float(np.sum(w * tm))


def rule(x, tau, s, kappa, b=0.0):
    """Centered member for one support observation: b + M(x - b) - M(0), with sigma = s / kappa."""
    sig = s / kappa
    zero = post_mean([0.0], tau, sig, s * s)
    return np.array([b + post_mean([v - b], tau, sig, s * s) - zero for v in np.atleast_1d(x)])


def lam(a, tau):
    """lambda = 1 - Var(T), T with density proportional to exp{-a rho_tau(-t)} phi(t), a = n * kappa."""
    f = lambda t: np.exp(-a * ((1 - tau) * t if t > 0 else -tau * t)) * norm.pdf(t)
    L = lambda g: quad(lambda t: g(t) * f(t), -np.inf, 0, epsabs=1e-13, epsrel=1e-11)[0]
    R = lambda g: quad(lambda t: g(t) * f(t), 0, np.inf, epsabs=1e-13, epsrel=1e-11)[0]
    Z = L(lambda t: 1.0) + R(lambda t: 1.0)
    m1 = (L(lambda t: t) + R(lambda t: t)) / Z
    m2 = (L(lambda t: t * t) + R(lambda t: t * t)) / Z
    return 1.0 - (m2 - m1 ** 2)


def os_risk(k, m, tau):
    """min over delta of E rho_tau(e_0 - e_(k:m) - delta) for i.i.d. N(0,1) errors, by quadrature."""
    x = np.linspace(-12, 12, 48001)
    dx = x[1] - x[0]
    f_os = m * comb(m - 1, k - 1) * norm.cdf(x) ** (k - 1) * norm.sf(x) ** (m - k) * norm.pdf(x)
    w = np.linspace(-14, 14, 5601)
    FW = np.array([np.sum(norm.cdf(wi + x) * f_os) * dx for wi in w])
    c = np.interp(tau, FW, w) + x
    return float(np.sum((-tau * c + c * norm.cdf(c) + norm.pdf(c)) * f_os) * dx)


def figure(path):
    """The drawing code lives in scripts/paperfigs.py, with the style shared by all the figures of the paper."""
    import paperfigs
    paperfigs.fig_family(path)


def table(path, taus=(0.5, 0.9, 0.95), ms=(1, 2, 3, 5, 10), gamma=1.0):
    """Risks divided by sigma_e * phi(z_tau), the risk of the oracle that knows the group effect."""
    rows, lo, hi = [], np.inf, -np.inf
    for tau in taus:
        phi = norm.pdf(norm.ppf(tau))
        for m in ms:
            bayes = np.sqrt(1 + gamma / (1 + m * gamma))
            pooled = np.sqrt(1 + gamma)
            risks = [os_risk(k, m, tau) / phi for k in range(1, m + 1)]
            kb, kq = int(np.argmin(risks)) + 1, int(np.ceil(tau * m))
            r_best, r_lock = risks[kb - 1], risks[kq - 1]
            e_best, e_lock = (r_best - 1) / (bayes - 1), (r_lock - 1) / (bayes - 1)
            lo, hi = min(lo, e_best), max(hi, e_best)
            rows.append(f"{tau:g} & {m} & {pooled:.3f} & {bayes:.3f} & {r_best:.3f} ($k={kb}$) & {e_best:.2f} & "
                        f"{r_lock:.3f} ($k={kq}$) & {e_lock:.2f} \\\\")
    body = []
    for i, r in enumerate(rows):
        if i and i % len(ms) == 0:
            body.append("\\addlinespace")
        body.append(r)
    tex = ["% Generated by scripts/fig_theory.py (exact, by quadrature). Do not edit by hand.",
           "\\begin{tabular}{rrcccccc}", "\\toprule",
           " & & & & \\multicolumn{2}{c}{Best order statistic} & \\multicolumn{2}{c}{Locked, $k=\\lceil\\tau m\\rceil$} \\\\",
           "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
           "$\\tau$ & $m$ & Pooled & Bayes & risk & excess ratio & risk & excess ratio \\\\", "\\midrule"]
    tex += body + ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(tex) + "\n")
    return lo, hi


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    figure(os.path.join(ROOT, "figures", "fig_family.pdf"))
    lo, hi = table(os.path.join(ROOT, "tables", "tab_gmm.tex"))
    print(f"fig_family.pdf and tab_gmm.tex written; excess ratio of the best order statistic: {lo:.2f} to {hi:.2f}")
    print("lambda_1(1) at tau = 0.95:", round(lam(1.0, 0.95), 4), "| at tau = 0.5:", round(lam(1.0, 0.5), 4))
