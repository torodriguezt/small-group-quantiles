"""Check the closed form of the shrinkage weight at the linear end:
   lambda_n(kappa) = 1 - Var(T) = n kappa Cov(T, 1{T>0}),  T ~ p(t) prop. to exp{-n kappa rho_tau(-t)} phi(t),
against the slopes measured in linear_limit.py (s = 300)."""
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

def lam(n, kappa, tau):
    a = n * kappa
    f = lambda t: np.exp(-a * ((1 - tau) * t if t > 0 else -tau * t)) * norm.pdf(t)
    Z = quad(f, -np.inf, 0)[0] + quad(f, 0, np.inf)[0]
    m1 = (quad(lambda t: t * f(t), -np.inf, 0)[0] + quad(lambda t: t * f(t), 0, np.inf)[0]) / Z
    m2 = (quad(lambda t: t * t * f(t), -np.inf, 0)[0] + quad(lambda t: t * t * f(t), 0, np.inf)[0]) / Z
    pos = quad(f, 0, np.inf)[0] / Z
    tpos = quad(lambda t: t * f(t), 0, np.inf)[0] / Z
    return 1 - (m2 - m1 ** 2), a * (tpos - m1 * pos), m1

measured = {(0.95, 1, 1.0): 0.302, (0.95, 3, 1.0): 0.537, (0.95, 5, 0.5): 0.502, (0.95, 1, 5.0): 0.619,
            (0.5, 1, 1.0): 0.321, (0.5, 3, 2.0): 0.849, (0.5, 5, 0.2): 0.321}
for (tau, n, kappa), w in measured.items():
    l1, l2, m1 = lam(n, kappa, tau)
    print(f"tau={tau} n={n} kappa={kappa}: 1-Var(T)={l1:.3f}  n*kappa*Cov(T,1[T>0])={l2:.3f}  measured slope (s=300)={w:.3f}")
print("lambda_1(kappa) at tau=0.95:", " ".join(f"{k}:{lam(1, k, 0.95)[0]:.3f}" for k in (0.01, 0.1, 1, 10, 100, 1000)))
