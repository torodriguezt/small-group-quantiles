# Gibbs sampler (Kozumi-Kobayashi) MCMC benchmark for the two-level hierarchical
# quantile regression, using the same design, scenarios, quantiles and seeds as
# the paper's HMC table, so every (scenario, tau, rep) cell is a paired match.
# It targets the same posterior as EM-INLA via the ALD normal-exponential mixture:
#   y_i | v_i ~ N(mu_i + theta v_i, kappa2 sigma v_i),  v_i ~ Exp(1/sigma)
#   mu_i = x_i' beta + u1_{g1(i)} + u2_{g2(i)}
# All full conditionals are closed form:
#   v_i                : GIG(1/2, chi_i, psi)  ->  1/v_i ~ InvGaussian
#   beta               : Gaussian (weighted regression)
#   u1, u2             : Gaussian per group
#   sigma1^2, sigma2^2 : inverse-gamma
#   sigma (ALD scale)  : inverse-gamma (stochastic version of the sigma M-step)
# Output matches the HMC table schema (method="GIBBS") plus a per-cell
# convergence CSV (Rhat, ESS).

# sim_lib.R may live in the cwd or under R/ (depending on where this is run)
source(if (file.exists("sim_lib.R")) "sim_lib.R" else "R/sim_lib.R")

if (!requireNamespace("posterior", quietly = TRUE)) install.packages("posterior")

# Configuration
# (identical to 02_comparison_methods.R, so it is comparable to HMC)
N         <- 600L
J1        <- 25L
J2        <- 8L
R         <- 25L
SCENARIOS <- c("M1","M2","M3","M4")
TAUS      <- c(0.10, 0.25, 0.50, 0.75, 0.90)
BASE_SEED <- 7000L                     # <- same base seed as HMC

# Gibbs sampler settings
GIBBS_CHAINS <- 4L
GIBBS_ITER   <- 3000L                  # total per chain
GIBBS_WARMUP <- 1500L
GIBBS_THIN   <- 1L

# OUT: a separate file by default. To merge directly into the HMC table, set
# it to "tabla_costo_25.csv" (identical schema; the 02 summary would then
# aggregate the GIBBS rows automatically).
OUT      <- "tabla_costo_gibbs.csv"
OUT_DIAG <- "tabla_gibbs_diag.csv"

# Samplers
# Inverse-Gaussian (Michael, Schucany & Haas 1976), vectorized
rinvgauss_v <- function(n, mu, lambda) {
  y <- rnorm(n)^2
  x <- mu + (mu^2 * y) / (2 * lambda) -
       (mu / (2 * lambda)) * sqrt(4 * mu * lambda * y + mu^2 * y^2)
  u <- runif(n)
  ifelse(u <= mu / (mu + x), x, mu^2 / x)
}

# Per-group sum robust to non-contiguous / lexicographically ordered labels
gsum <- function(vals, g, J) {
  s <- rowsum(vals, g)
  out <- numeric(J)
  out[as.integer(rownames(s))] <- s[, 1]
  out
}

# Gibbs wrapper
fit_gibbs <- function(d, tau,
                      n_chains = GIBBS_CHAINS, iter = GIBBS_ITER,
                      warmup = GIBBS_WARMUP, thin = GIBBS_THIN, seed = 1L,
                      a_sigma = 1e-2, b_sigma = 1e-2,
                      a_re = 1e-2, b_re = 1e-2, prec_beta = 1e-4) {
  t0     <- proc.time()[["elapsed"]]
  theta  <- (1 - 2 * tau) / (tau * (1 - tau))
  kappa2 <- 2 / (tau * (1 - tau))

  y  <- d$y; g1 <- d$g1; g2 <- d$g2
  N  <- length(y); Jg1 <- max(g1); Jg2 <- max(g2)
  X  <- cbind(1, d$x1, d$x2); p <- ncol(X)
  Pbeta <- diag(prec_beta, p)

  keep_len <- length(seq.int(warmup + 1L, iter, by = thin))
  vn <- c("b0", "b1", "b2", "sd1", "sd2")
  draws <- array(NA_real_, dim = c(keep_len, n_chains, length(vn)),
                 dimnames = list(NULL, NULL, vn))

  for (ch in seq_len(n_chains)) {
    set.seed(seed * 1000L + ch)
    beta  <- as.numeric(solve(crossprod(X), crossprod(X, y)))  # OLS init
    u1 <- rep(0, Jg1); u2 <- rep(0, Jg2)
    sigma <- max(sd(y - as.numeric(X %*% beta)), 1)
    s1 <- 25; s2 <- 25
    ki <- 0L

    for (it in seq_len(iter)) {
      # v_i : GIG(1/2, chi, psi) via 1/v ~ InvGaussian
      mu  <- as.numeric(X %*% beta) + u1[g1] + u2[g2]
      r   <- y - mu
      chi <- pmax(r^2 / (sigma * kappa2), 1e-10)
      psi <- theta^2 / (sigma * kappa2) + 2 / sigma
      inv_v <- rinvgauss_v(N, mu = sqrt(psi / chi), lambda = psi)
      v   <- 1 / pmax(inv_v, 1e-8)
      wt  <- pmin(1 / (kappa2 * sigma * v), 1e8)
      ystar <- y - theta * v

      # beta | . (weighted Gaussian regression)
      rb   <- ystar - u1[g1] - u2[g2]
      Xw   <- X * wt
      prec <- crossprod(Xw, X) + Pbeta
      bvec <- crossprod(Xw, rb)
      L    <- chol(prec)                                  # prec = L' L
      mstar <- backsolve(L, forwardsolve(t(L), bvec))
      beta  <- as.numeric(mstar + backsolve(L, rnorm(p)))

      # u1_j | .
      r1  <- ystar - as.numeric(X %*% beta) - u2[g2]
      sw1 <- gsum(wt, g1, Jg1); swr1 <- gsum(wt * r1, g1, Jg1)
      pr1 <- sw1 + 1 / s1
      u1  <- rnorm(Jg1, swr1 / pr1, sqrt(1 / pr1))

      # u2_k | .
      r2  <- ystar - as.numeric(X %*% beta) - u1[g1]
      sw2 <- gsum(wt, g2, Jg2); swr2 <- gsum(wt * r2, g2, Jg2)
      pr2 <- sw2 + 1 / s2
      u2  <- rnorm(Jg2, swr2 / pr2, sqrt(1 / pr2))

      # random-effect variances
      s1 <- 1 / rgamma(1, a_re + Jg1 / 2, rate = b_re + 0.5 * sum(u1^2))
      s2 <- 1 / rgamma(1, a_re + Jg2 / 2, rate = b_re + 0.5 * sum(u2^2))

      # sigma (ALD scale)
      mu <- as.numeric(X %*% beta) + u1[g1] + u2[g2]
      r  <- y - mu
      A  <- (r - theta * v)^2 / (2 * kappa2 * v) + v
      sigma <- 1 / rgamma(1, a_sigma + 1.5 * N, rate = b_sigma + sum(A))

      # store
      if (it > warmup && ((it - warmup) %% thin == 0)) {
        ki <- ki + 1L
        draws[ki, ch, ] <- c(beta[1], beta[2], beta[3], sqrt(s1), sqrt(s2))
      }
    }
  }

  # posterior summary + diagnostics
  da <- posterior::as_draws_array(draws)
  sm <- posterior::summarise_draws(da, "mean", "rhat", "ess_bulk")
  gv <- function(nm, col) sm[[col]][match(nm, sm$variable)]

  pooled <- function(nm) as.vector(draws[, , nm])          # draws x chains
  ci <- rbind(quantile(pooled("b0"), c(0.025, 0.975)),
              quantile(pooled("b1"), c(0.025, 0.975)),
              quantile(pooled("b2"), c(0.025, 0.975)))
  rownames(ci) <- c("b0","b1","b2"); colnames(ci) <- c("lo","hi")

  list(ok = TRUE,
       b0 = gv("b0","mean"), b1 = gv("b1","mean"), b2 = gv("b2","mean"),
       sd1 = gv("sd1","mean"), sd2 = gv("sd2","mean"),
       rhat = max(sm$rhat, na.rm = TRUE),
       ess  = min(sm$ess_bulk, na.rm = TRUE),
       time = proc.time()[["elapsed"]] - t0, ci = ci)
}

# Run
done <- function(sc, tau, r) {
  if (!file.exists(OUT)) return(FALSE)
  df <- read.csv(OUT)
  any(df$scenario == sc & abs(df$tau - tau) < 1e-8 & df$method == "GIBBS" & df$rep == r)
}
append_row <- function(row, file) {
  write.table(row, file, sep = ",", row.names = FALSE,
              col.names = !file.exists(file), append = file.exists(file))
}

for (sc in SCENARIOS) {
  for (r in seq_len(R)) {
    seed <- BASE_SEED + r
    d <- simulate_data(N, J1, J2, scenario = sc, seed = seed)
    for (tau in TAUS) {
      if (done(sc, tau, r)) next
      ts  <- true_slopes(sc, tau)
      fit <- tryCatch(fit_gibbs(d, tau, seed = seed),
                      error = function(e) { message(conditionMessage(e)); list(ok = FALSE) })
      if (isFALSE(fit$ok)) {
        append_row(data.frame(scenario=sc, tau=tau, method="GIBBS", rep=r,
                              pinball=NA, b1=NA, b2=NA, sd1=NA, sd2=NA, time=NA, ok=0), OUT)
        next
      }
      resid <- d$y - (fit$b0 + fit$b1 * d$x1 + fit$b2 * d$x2)   # fixed effects
      append_row(data.frame(scenario=sc, tau=tau, method="GIBBS", rep=r,
                            pinball = check_loss(resid, tau),
                            b1 = if (ts$evaluable) fit$b1 else NA,
                            b2 = if (ts$evaluable) fit$b2 else NA,
                            sd1 = fit$sd1, sd2 = fit$sd2,
                            time = fit$time, ok = 1), OUT)
      append_row(data.frame(scenario=sc, tau=tau, rep=r,
                            rhat = round(fit$rhat, 4),
                            ess_min = round(fit$ess, 1)), OUT_DIAG)
    }
    cat(sprintf("[%s] %s rep %d/%d listo\n", format(Sys.time(), "%H:%M:%S"), sc, r, R))
  }
}

# Summary
v <- read.csv(OUT); v <- v[v$ok == 1 & v$method == "GIBBS", ]
agg <- do.call(rbind, by(v, list(v$scenario, v$tau), function(s) {
  ev <- !all(is.na(s$b1))
  data.frame(
    scenario = s$scenario[1], tau = s$tau[1], method = "GIBBS",
    t_s      = round(mean(s$time, na.rm=TRUE), 1),
    pinball  = round(mean(s$pinball, na.rm=TRUE), 4),
    RMSE_b1  = if (ev) round(sqrt(mean((s$b1-TRUE_B1)^2, na.rm=TRUE)),3) else NA,
    Bias_b1  = if (ev) round(mean(s$b1-TRUE_B1, na.rm=TRUE),3) else NA,
    RMSE_b2  = if (ev) round(sqrt(mean((s$b2-TRUE_B2)^2, na.rm=TRUE)),3) else NA,
    Bias_b2  = if (ev) round(mean(s$b2-TRUE_B2, na.rm=TRUE),3) else NA,
    RMSE_sd1 = round(sqrt(mean((s$sd1-TRUE_SD1)^2, na.rm=TRUE)),3),
    RMSE_sd2 = round(sqrt(mean((s$sd2-TRUE_SD2)^2, na.rm=TRUE)),3))
}))
agg <- agg[order(agg$scenario, agg$tau), ]
write.csv(agg, "tabla_gibbs_resumen.csv", row.names = FALSE)

if (file.exists(OUT_DIAG)) {
  dg <- read.csv(OUT_DIAG)
  conv <- do.call(rbind, by(dg, list(dg$scenario, dg$tau), function(s) data.frame(
    scenario=s$scenario[1], tau=s$tau[1],
    rhat_mean=round(mean(s$rhat, na.rm=TRUE),3),
    rhat_max =round(max(s$rhat, na.rm=TRUE),3),
    ess_min  =round(min(s$ess_min, na.rm=TRUE),0))))
  conv <- conv[order(conv$scenario, conv$tau), ]
  write.csv(conv, "tabla_gibbs_convergencia.csv", row.names = FALSE)
  cat("\nConvergencia (Rhat / ESS) por escenario/tau:\n"); print(conv)
}
cat("\nResumen en tabla_gibbs_resumen.csv\n"); print(agg)
