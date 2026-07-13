# Shared simulation library: the M1-M4 two-level data-generating process, true
# parameter values, and method wrappers returning a common format. EM-INLA,
# EQREM and HMC handle two nested levels; qrLMM/lqmm are single-level only.

suppressPackageStartupMessages({ library(INLA) })
THREADS <- 8L
inla.setOption(num.threads = THREADS)
try(inla.setOption(inla.mode = "compact"), silent = TRUE)

# DGP constants
TRUE_B0 <- 250; TRUE_B1 <- 10; TRUE_B2 <- -5
TRUE_SD1 <- 8; TRUE_SD2 <- 4

# ALD sampler via the normal-exponential mixture
rald <- function(n, mu, sigma, tau) {
  theta <- (1 - 2*tau)/(tau*(1-tau)); kappa2 <- 2/(tau*(1-tau))
  v <- rexp(n, rate = 1/sigma); z <- rnorm(n)
  mu + theta*v + sqrt(kappa2*sigma*v)*z
}

# Two-level DGP (student -> school -> city)
simulate_data <- function(n, J1, J2, scenario = "M1", seed = 1L) {
  set.seed(seed)
  g1 <- ((seq_len(n) - 1L) %% J1) + 1L
  sc <- ((seq_len(J1) - 1L) %% J2) + 1L
  g2 <- sc[g1]
  x1 <- runif(n, 0, 2); x2 <- rnorm(n)
  u1 <- rnorm(J1, 0, TRUE_SD1); u2 <- rnorm(J2, 0, TRUE_SD2)
  base <- TRUE_B0 + TRUE_B1*x1 + TRUE_B2*x2 + u1[g1] + u2[g2]
  eps <- switch(scenario,
                M1 = rnorm(n, 0, 15),
                M2 = rt(n, df = 3) * 3,
                M3 = rnorm(n, 0, 10*(1 + 0.2*x1)),
                M4 = rald(n, 0, exp(2 + 0.5*x1), 0.5),
                stop("unknown scenario"))
  data.frame(y = base + eps, x1 = x1, x2 = x2,
             g1 = as.integer(g1), g2 = as.integer(g2))
}

# Single-level DGP (to validate qrLMM/lqmm, which take only one grouping factor)
simulate_data_1lev <- function(n, J1, scenario = "M1", seed = 1L) {
  set.seed(seed)
  g1 <- ((seq_len(n) - 1L) %% J1) + 1L
  x1 <- runif(n, 0, 2); x2 <- rnorm(n)
  u1 <- rnorm(J1, 0, TRUE_SD1)
  base <- TRUE_B0 + TRUE_B1*x1 + TRUE_B2*x2 + u1[g1]
  eps <- switch(scenario,
                M1 = rnorm(n, 0, 15), M2 = rt(n, df = 3) * 3,
                M3 = rnorm(n, 0, 10*(1 + 0.2*x1)),
                M4 = rald(n, 0, exp(2 + 0.5*x1), 0.5))
  data.frame(y = base + eps, x1 = x1, x2 = x2, g1 = as.integer(g1))
}

# True slope values (evaluable depending on scenario/tau)
true_slopes <- function(scenario, tau) {
  evaluable <- (scenario %in% c("M1","M2")) || (abs(tau - 0.5) < 1e-8)
  list(b1 = TRUE_B1, b2 = TRUE_B2, evaluable = evaluable)
}

# check loss (pinball)
check_loss <- function(resid, tau) mean(resid * (tau - (resid < 0)))

# EM-INLA (two levels): empirical Bayes, closed-form EM, INLA M-step
fit_eminla <- function(d, tau, init = NULL, final = TRUE,
                       max_iter = 40L, tol = 1e-4) {
  t0 <- proc.time()[["elapsed"]]
  theta <- (1 - 2*tau)/(tau*(1-tau)); kappa2 <- 2/(tau*(1-tau))
  
  if (is.null(init)) {
    fit0 <- inla(y ~ 1 + x1 + x2 +
                   f(g1, model="iid", constr=TRUE) +
                   f(g2, model="iid", constr=TRUE),
                 data = d, family = "gaussian",
                 control.predictor = list(compute = TRUE),
                 num.threads = THREADS)
    gamma  <- log(max(sqrt(1/fit0$summary.hyperpar[1,"mean"]), 1e-10))
    mu_est <- fit0$summary.fitted.values$mean
    prec1 <- 1/(15^2); prec2 <- 1/(15^2)
  } else {
    gamma <- log(init$sigma); prec1 <- init$prec1; prec2 <- init$prec2
    mu_est <- rep(mean(d$y), nrow(d))
  }
  
  fit <- NULL; iters <- 0L
  for (it in seq_len(max_iter)) {
    iters <- it
    sig <- exp(gamma); res <- d$y - mu_est
    chi <- pmax(res^2/(kappa2*sig), 1e-10)
    psi <- (theta^2/kappa2 + 2)/sig
    a <- pmax(sqrt(psi/chi), 1e-6); b <- sqrt(chi/psi) + 1/psi
    d$ytil <- d$y - theta/a; d$sc <- a/(kappa2*sig)
    fml <- eval(bquote(ytil ~ 1 + x1 + x2 +
                         f(g1, model="iid", hyper=list(prec=list(initial=.(log(prec1)),fixed=TRUE)), constr=TRUE) +
                         f(g2, model="iid", hyper=list(prec=list(initial=.(log(prec2)),fixed=TRUE)), constr=TRUE)))
    fit <- tryCatch(inla(fml, data=d, family="gaussian", scale=d$sc,
                         control.family=list(hyper=list(prec=list(initial=0,fixed=TRUE))),
                         control.predictor=list(compute=TRUE), num.threads=THREADS),
                    error=function(e) NULL)
    if (is.null(fit)) break
    prec1 <- 1/mean(fit$summary.random$g1$mean^2 + fit$summary.random$g1$sd^2)
    prec2 <- 1/mean(fit$summary.random$g2$mean^2 + fit$summary.random$g2$sd^2)
    mu_new <- fit$summary.fitted.values$mean; rn <- d$y - mu_new
    A <- pmax((rn^2*a - 2*theta*rn + theta^2*b)/(2*kappa2) + b, 1e-10)
    gn <- log(max((2/3)*mean(A), 1e-10))
    rel <- abs(gn - gamma)/max(abs(gamma), 1e-10)
    gamma <- gn; mu_est <- mu_new
    if (rel < tol && it > 2) break
  }
  if (is.null(fit)) return(list(ok = FALSE))
  
  fx <- fit$summary.fixed
  ci <- NULL
  if (final) {
    # Naive INLA CI (anticonservative; the valid interval is the separate bootstrap)
    ci <- cbind(fx[c("(Intercept)","x1","x2"), "0.025quant"],
                fx[c("(Intercept)","x1","x2"), "0.975quant"])
    rownames(ci) <- c("b0","b1","b2"); colnames(ci) <- c("lo","hi")
  }
  list(ok = TRUE,
       b0 = fx["(Intercept)","mean"], b1 = fx["x1","mean"], b2 = fx["x2","mean"],
       sd1 = sqrt(1/prec1), sd2 = sqrt(1/prec2),
       sigma = exp(gamma), prec1 = prec1, prec2 = prec2,
       iters = iters, time = proc.time()[["elapsed"]] - t0, ci = ci)
}

# EQREM (Bar et al.): frequentist, lmer M-step (two levels)
fit_eqrem <- function(d, tau, max_iter = 100L, tol = 1e-6, bahadur = TRUE) {
  if (!requireNamespace("lme4", quietly = TRUE))
    stop("fit_eqrem requires the 'lme4' package")
  t0 <- proc.time()[["elapsed"]]
  X <- cbind(1, d$x1, d$x2)
  beta <- as.numeric(solve(crossprod(X), crossprod(X, d$y)))  # OLS init
  v1 <- rep(0, max(d$g1)); v2 <- rep(0, max(d$g2))
  sd1 <- sd2 <- NA_real_; ll_old <- Inf; iters <- 0L
  for (it in seq_len(max_iter)) {
    iters <- it
    mu <- as.numeric(X %*% beta) + v1[d$g1] + v2[d$g2]
    u  <- d$y - mu
    w  <- pmax(abs(u), 1e-6)                      # E[w|.] = |u|
    d$ytil <- d$y - (1 - 2*tau)*w; d$wt <- 1/w     # var = w  => weight 1/w
    m <- lme4::lmer(ytil ~ x1 + x2 + (1|g1) + (1|g2),
                    data = d, weights = d$wt,
                    control = lme4::lmerControl(calc.derivs = FALSE))
    beta <- lme4::fixef(m)
    re <- lme4::ranef(m)
    v1[] <- 0; v2[] <- 0
    v1[as.integer(rownames(re$g1))] <- re$g1[,1]
    v2[as.integer(rownames(re$g2))] <- re$g2[,1]
    vc <- as.data.frame(lme4::VarCorr(m))
    sd1 <- vc$sdcor[vc$grp == "g1"]; sd2 <- vc$sdcor[vc$grp == "g2"]
    ll <- -2*sum(check_loss(u, tau))*length(u)     # -2 * sum of check loss
    if (abs(ll - ll_old) < tol && it > 2) break
    ll_old <- ll
  }
  # Bahadur CI for fixed effects: a.var = q(1-q)/f(0)^2 (X'X)^{-1}
  ci <- NULL
  if (bahadur) {
    mu <- as.numeric(X %*% beta) + v1[d$g1] + v2[d$g2]
    u  <- d$y - mu
    f0 <- density(u, from = 0, to = 0, n = 1)$y      # residual density at 0
    f0 <- max(f0, 1e-6)
    avar <- (tau*(1-tau)/f0^2) * solve(crossprod(X))
    se <- sqrt(diag(avar))
    est <- as.numeric(beta)
    ci <- cbind(est - 1.96*se, est + 1.96*se)
    rownames(ci) <- c("b0","b1","b2"); colnames(ci) <- c("lo","hi")
  }
  list(ok = TRUE, b0 = beta[1], b1 = beta[2], b2 = beta[3],
       sd1 = sd1, sd2 = sd2, iters = iters,
       time = proc.time()[["elapsed"]] - t0, ci = ci)
}

# HMC (brms + asym_laplace, two levels): full Bayes
fit_hmc <- function(d, tau, seed = 1L, iter = 2000L, warmup = 1000L) {
  if (!requireNamespace("brms", quietly = TRUE))
    stop("fit_hmc requires 'brms' and a Stan backend")
  t0 <- proc.time()[["elapsed"]]
  d$g1 <- factor(d$g1); d$g2 <- factor(d$g2)
  fit <- brms::brm(
    brms::bf(y ~ 1 + x1 + x2 + (1|g1) + (1|g2), quantile = tau),
    data = d, family = brms::asym_laplace(),
    chains = 4, iter = iter, warmup = warmup, cores = THREADS,
    seed = seed, refresh = 0, silent = 2)
  fx <- brms::fixef(fit)              # mean + Q2.5/Q97.5
  sd <- brms::VarCorr(fit)
  sd1 <- sd$g1$sd[1,"Estimate"]; sd2 <- sd$g2$sd[1,"Estimate"]
  ci <- rbind(fx["Intercept", c("Q2.5","Q97.5")],
              fx["x1", c("Q2.5","Q97.5")],
              fx["x2", c("Q2.5","Q97.5")])
  rownames(ci) <- c("b0","b1","b2"); colnames(ci) <- c("lo","hi")
  rh <- tryCatch(max(brms::rhat(fit), na.rm = TRUE), error = function(e) NA_real_)
  list(ok = TRUE, b0 = fx["Intercept","Estimate"],
       b1 = fx["x1","Estimate"], b2 = fx["x2","Estimate"],
       sd1 = sd1, sd2 = sd2, rhat = rh,
       time = proc.time()[["elapsed"]] - t0, ci = ci)
}

# qrLMM (SAEM, single level): single-level validation only
fit_qrlmm_1lev <- function(d, tau) {
  if (!requireNamespace("qrLMM", quietly = TRUE))
    stop("fit_qrlmm_1lev requires 'qrLMM'")
  t0 <- proc.time()[["elapsed"]]
  X <- cbind(1, d$x1, d$x2); Z <- matrix(1, nrow(d), 1)
  res <- tryCatch(qrLMM::QRLMM(y = d$y, x = X, z = Z, groups = d$g1,
                               p = tau, MaxIter = 300, M = 20,
                               show.convergence = FALSE),
                  error = function(e) NULL)
  if (is.null(res)) return(list(ok = FALSE))
  b <- as.numeric(res$res$beta)
  se <- tryCatch(as.numeric(res$res$std.error)[1:3], error = function(e) rep(NA,3))
  sd1 <- tryCatch(sqrt(res$res$sigmas), error = function(e) NA_real_)  # version-dependent
  ci <- cbind(b - 1.96*se, b + 1.96*se)
  rownames(ci) <- c("b0","b1","b2"); colnames(ci) <- c("lo","hi")
  list(ok = TRUE, b0 = b[1], b1 = b[2], b2 = b[3], sd1 = sd1, sd2 = NA_real_,
       time = proc.time()[["elapsed"]] - t0, ci = ci)
}