# Hierarchical Bayesian Quantile Regression — SABER 11

Estimation of the effect of socioeconomic covariates on the **80th percentile** of SABER 11 exam scores (Antioquia, 2023-2), using hierarchical Bayesian quantile regression with a student → school → municipality structure.

## Algorithm: EM with INLA

Standard approaches fail for this model: MCMC (HMC/NUTS) diverges due to the non-differentiable ALD likelihood, Variational Bayes fails to adapt step-sizes, and R-INLA does not support the ALD family directly. The solution exploits the **normal-exponential mixture** representation of the Asymmetric Laplace Distribution (Kozumi & Kobayashi, 2011):

$$y_i \mid w_i \sim \mathcal{N}\!\left(\mu_i + \delta\, w_i,\;\sqrt{\gamma\, w_i}\right), \qquad w_i \sim \text{Exp}(1/\sigma)$$

where $\delta = \sigma(1-2\tau)/[\tau(1-\tau)]$ and $\gamma = 2\sigma^2/[\tau(1-\tau)]$. Conditioning on the latent weights $w_i$ makes the model Gaussian — exactly what INLA handles efficiently.

An **EM algorithm** alternates between two closed-form steps:

| Step | What it does | Cost |
|------|-------------|------|
| **E-step (INLA)** | Fix $w_i$, fit weighted hierarchical Gaussian model: $\tilde{y}_i = y_i - \delta w_i$, precision $\propto 1/w_i$ | ~20 s (415K obs) |
| **M-step (GIG)** | Fix parameters, update $w_i = \mathbb{E}[w_i \mid r_i, \sigma]$ from the GIG(1/2, a, b) posterior (closed form) | instant |

Updates are **damped** (factor 0.3) to avoid oscillations. Convergence is reached when the relative change in $\sigma_{\text{ALD}}$ falls below 0.01 (~25 iterations, ~10 min total). A final unrestricted INLA run produces full posterior marginals.

### Hierarchical structure

$$\mu_i = \beta_0 + X_i\beta + \alpha_{j[i]} + \gamma_{k[i]}, \qquad \alpha_j \sim \mathcal{N}(0, \sigma_{\text{school}}^2), \quad \gamma_k \sim \mathcal{N}(0, \sigma_{\text{muni}}^2)$$

Priors: PC priors with $P(\sigma > 50) = 0.01$; default INLA Gaussian priors on $\beta$.

### Limitations

- EM does not propagate uncertainty in $w_i$ — credible intervals may be slightly optimistic.
- The ALD as a working likelihood underestimates posterior variance (Sriram et al., 2013).

See [metodologia.md](metodologia.md) for full derivations and references.

## Data

`SB11_20232.TXT` — SABER 11 results, 2023-2, published by [ICFES](https://www.icfes.gov.co/). Not included due to size (~450 MB); place in project root.

**Covariates**: socioeconomic stratum, mother/father education, internet access, work hours, school type (public/private).
**Random effects**: school and municipality intercepts.

## Project Structure

```
inla_ald_v2.R                  # EM-INLA algorithm (multiple quantiles)
simulacion_em_inla.R           # Simulation study: EM-INLA recovery
simulacion_em_inla_vs_stan.R   # Comparison: EM-INLA vs Stan MCMC
metodologia.md                 # Full method documentation
figuras/                       # Output plots
archivo/                       # Previous attempts (Stan, VB) — not used
```

## References

- Kozumi, H. & Kobayashi, G. (2011). Gibbs sampling methods for Bayesian quantile regression. *JSCS*.
- Yue, Y. R. & Rue, H. (2011). Bayesian inference for additive mixed quantile regression models. *CSDA*.
- Rue, H., Martino, S. & Chopin, N. (2009). Approximate Bayesian inference for latent Gaussian models using INLA. *JRSS-B*.
- Yu, K. & Moyeed, R. A. (2001). Bayesian quantile regression. *Statistics & Probability Letters*.
- Sriram, K., Ramamoorthi, R. V. & Ghosh, P. (2013). Posterior consistency of Bayesian quantile regression. *Bayesian Analysis*.
