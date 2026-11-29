"""Does the ALD posterior-mean family contain linear shrinkage of the group mean?
Claim: as s -> infinity with kappa = s/sigma fixed, M(r; sigma, s2) = s*m0(kappa) + w(kappa) * sum_i r_i + o(1),
with n*w(kappa) = 1 - Var_0(t) ranging over (0, 1). Checked for tau = 0.95, 0.05, 0.5."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from teb.core import posterior
rng = np.random.default_rng(1)
for tau in (0.95, 0.5):
    for n in (1, 3, 5):
        R = rng.normal(-1.6 if tau > 0.5 else 0.0, 1.4, (20000, n))
        print(f"tau={tau} n={n}:")
        for kappa in (0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0):
            row = []
            for s in (3.0, 30.0, 300.0):
                M = posterior(R, tau, s / kappa, s * s)["M"]
                Sr = R.sum(axis=1)
                A = np.column_stack([np.ones_like(Sr), Sr])
                coef, *_ = np.linalg.lstsq(A, M, rcond=None)
                resid = M - A @ coef
                row.append((coef[1] * n, 1 - resid.var() / M.var(), np.abs(resid).max()))
            print(f"   kappa={kappa:5.2f}: total weight n*w (R^2, max |nonlinear part|) at s=3: {row[0][0]:.3f} ({row[0][1]:.4f}, {row[0][2]:.3f}) | "
                  f"s=30: {row[1][0]:.3f} ({row[1][1]:.6f}, {row[1][2]:.4f}) | s=300: {row[2][0]:.3f} ({row[2][1]:.8f}, {row[2][2]:.5f})")
