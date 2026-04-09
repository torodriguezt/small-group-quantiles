# ==============================================================================
# ESTUDIO DE SIMULACIÓN: EM-INLA vs HMC (Stan)
# REGRESIÓN CUANTÍLICA JERÁRQUICA
#
# Dos escenarios sobre UN SOLO dataset cada uno, 5 cuantiles:
#   A) Homocedástico: eps ~ N(0, sigma^2)
#   B) Heterocedástico: eps ~ N(0, (sigma_base + delta*x1)^2)
#
# Comparación:
#   - EM-INLA  (aproximación determinista, rápida)
#   - HMC/Stan (muestreo MCMC, gold standard bayesiano)
#   - quantreg::rq() como benchmark frecuentista (sin efectos aleatorios)
#
# Métricas: sesgo, RMSE, cobertura 95%, tiempo de ejecución
# ==============================================================================
library(INLA)
library(rstan)
library(quantreg)
if (!requireNamespace("HDInterval", quietly = TRUE))
  install.packages("HDInterval")
library(HDInterval)

# Compilar modelo Stan una sola vez
rstan_options(auto_write = TRUE)
options(mc.cores = parallel::detectCores())
stan_model_compiled <- stan_model("simulacion_modelo.stan")

# ==============================================================================
# 1. FUNCIÓN EM-INLA (la misma del algoritmo validado)
# ==============================================================================
em_inla_qr <- function(data, tau, max_iter = 80, tol = 1e-4, verbose = TRUE) {

  N <- nrow(data)
  theta <- (1 - 2 * tau) / (tau * (1 - tau))
  kappa2 <- 2 / (tau * (1 - tau))

  # Fase 0
  formula_free <- y ~ x1 + x2 +
    f(school_idx, model = "iid", constr = TRUE) +
    f(muni_idx, model = "iid", constr = TRUE)

  fit0 <- inla(formula_free, data = data, family = "gaussian",
               control.compute = list(config = TRUE), verbose = FALSE)

  sigma_est <- sqrt(1 / fit0$summary.hyperpar[1, "mean"])
  prec_school <- 1 / (15^2)
  prec_muni <- 1 / (15^2)
  mu_est <- fit0$summary.fitted.values$mean

  for (iter in 1:max_iter) {

    gamma2 <- sigma_est * kappa2
    res <- data$y - mu_est
    chi <- pmax((res^2) / gamma2, 1e-10)
    psi <- (theta^2) / gamma2 + (2 / sigma_est)

    inv_w <- pmax(sqrt(psi / chi), 1e-6)
    w <- sqrt(chi / psi) + (1 / psi)

    data$y_tilde <- data$y - (theta / inv_w)
    data$scale_vec <- inv_w / gamma2

    formula_fixed <- y_tilde ~ x1 + x2 +
      f(school_idx, model = "iid",
        hyper = list(prec = list(initial = log(prec_school), fixed = TRUE)),
        constr = TRUE) +
      f(muni_idx, model = "iid",
        hyper = list(prec = list(initial = log(prec_muni), fixed = TRUE)),
        constr = TRUE)

    fit_em <- inla(formula_fixed, data = data, family = "gaussian",
                   scale = data$scale_vec,
                   control.family = list(
                     hyper = list(prec = list(initial = 0, fixed = TRUE))
                   ), verbose = FALSE)

    new_var_sch <- mean(fit_em$summary.random$school_idx$mean^2 +
                        fit_em$summary.random$school_idx$sd^2)
    new_var_mun <- mean(fit_em$summary.random$muni_idx$mean^2 +
                        fit_em$summary.random$muni_idx$sd^2)

    prec_school <- 1 / (0.5 * (1/prec_school) + 0.5 * new_var_sch)
    prec_muni   <- 1 / (0.5 * (1/prec_muni)   + 0.5 * new_var_mun)

    mu_est <- fit_em$summary.fitted.values$mean
    res_new <- data$y - mu_est

    term1 <- (inv_w / (2 * kappa2)) * res_new^2
    term2 <- (theta / kappa2) * res_new
    term3 <- ((theta^2) / (2 * kappa2) + 1) * w
    sigma_new <- mean(term1 - term2 + term3)

    rel_change <- abs(sigma_new - sigma_est) / max(abs(sigma_est), 1e-10)
    sigma_est <- sigma_new

    if (verbose) {
      cat(sprintf("  Iter %2d: sigma=%.3f SD_sch=%.2f SD_mun=%.2f rel=%.5f\n",
                  iter, sigma_est, sqrt(1/prec_school), sqrt(1/prec_muni),
                  rel_change))
    }

    if (rel_change < tol && iter > 2) break
  }

  # Ajuste final
  fit_final <- inla(formula_fixed, data = data, family = "gaussian",
                    scale = data$scale_vec,
                    control.family = list(
                      hyper = list(prec = list(initial = 0, fixed = TRUE))
                    ),
                    control.compute = list(config = TRUE), verbose = FALSE)

  fixed <- fit_final$summary.fixed

  # HDI 95% desde las marginales posteriores de INLA
  hdi_b0 <- inla.hpdmarginal(0.95, fit_final$marginals.fixed[["(Intercept)"]])
  hdi_b1 <- inla.hpdmarginal(0.95, fit_final$marginals.fixed[["x1"]])
  hdi_b2 <- inla.hpdmarginal(0.95, fit_final$marginals.fixed[["x2"]])

  list(
    beta0_est = fixed["(Intercept)", "mean"],
    beta0_lo  = hdi_b0[1, "low"],
    beta0_hi  = hdi_b0[1, "high"],
    beta1_est = fixed["x1", "mean"],
    beta1_lo  = hdi_b1[1, "low"],
    beta1_hi  = hdi_b1[1, "high"],
    beta2_est = fixed["x2", "mean"],
    beta2_lo  = hdi_b2[1, "low"],
    beta2_hi  = hdi_b2[1, "high"],
    sigma     = sigma_est,
    sd_sch    = sqrt(1/prec_school),
    sd_mun    = sqrt(1/prec_muni),
    n_iter    = iter
  )
}

# ==============================================================================
# 2. FUNCIÓN HMC/Stan
# ==============================================================================
hmc_stan_qr <- function(data, tau, stan_model,
                        n_chains = 4, n_iter = 2000, n_warmup = 1000,
                        verbose = TRUE) {

  # Construir mapeo colegio -> municipio (pares unicos)
  mapping <- unique(data.frame(
    col  = data$school_idx,
    mun  = data$muni_idx
  ))
  mapping <- mapping[order(mapping$col), ]

  stan_data <- list(
    N         = nrow(data),
    J_sch     = max(data$school_idx),
    J_mun     = max(data$muni_idx),
    school_idx = data$school_idx,
    muni_idx  = data$muni_idx,
    x1        = data$x1,
    x2        = data$x2,
    y         = data$y,
    tau       = tau,
    N2        = nrow(mapping),
    col2      = mapping$col,
    mun2      = mapping$mun
  )

  fit <- sampling(stan_model, data = stan_data,
                  chains = n_chains, iter = n_iter, warmup = n_warmup,
                  refresh = ifelse(verbose, 200, 0),
                  control = list(adapt_delta = 0.90, max_treedepth = 12))

  # Extraer muestras posteriores y calcular HDI 95%
  samples <- rstan::extract(fit)
  summ    <- summary(fit)$summary

  hdi_b0 <- hdi(samples$beta0, credMass = 0.95)
  hdi_b1 <- hdi(samples$beta1, credMass = 0.95)
  hdi_b2 <- hdi(samples$beta2, credMass = 0.95)

  list(
    beta0_est = summ["beta0", "mean"],
    beta0_lo  = hdi_b0["lower"],
    beta0_hi  = hdi_b0["upper"],
    beta1_est = summ["beta1", "mean"],
    beta1_lo  = hdi_b1["lower"],
    beta1_hi  = hdi_b1["upper"],
    beta2_est = summ["beta2", "mean"],
    beta2_lo  = hdi_b2["lower"],
    beta2_hi  = hdi_b2["upper"],
    sigma     = summ["sigma", "mean"],
    sd_sch    = summ["sd_cole", "mean"],
    sd_mun    = summ["sd_mun", "mean"],
    n_eff_min = min(summ[c("beta0","beta1","beta2","sigma"), "n_eff"]),
    rhat_max  = max(summ[c("beta0","beta1","beta2","sigma"), "Rhat"])
  )
}

# ==============================================================================
# 3. FUNCIONES PARA CALCULAR CUANTILES VERDADEROS
# ==============================================================================
true_params_A <- function(tau, beta0, beta1, beta2, sigma) {
  list(beta0 = beta0 + qnorm(tau) * sigma, beta1 = beta1, beta2 = beta2)
}

true_params_B <- function(tau, beta0, beta1, beta2, sigma_base, delta) {
  list(
    beta0 = beta0 + qnorm(tau) * sigma_base,
    beta1 = beta1 + qnorm(tau) * delta,
    beta2 = beta2
  )
}

# ==============================================================================
# 4. PARÁMETROS GLOBALES
# ==============================================================================
taus <- c(0.10, 0.25, 0.50, 0.75, 0.90)
N_mc <- 20       # réplicas Monte Carlo (aumentar a 50+ para paper)
N_obs <- 3000
J_sch <- 50
J_mun <- 20

beta0_base  <- 250.0
beta1_true  <- 10.0
beta2_true  <- -5.0
sd_sch_true <- 15.0
sd_mun_true <- 8.0
sigma_error <- 15.0   # Escenario A
sigma_base  <- 10.0   # Escenario B: parte constante
delta_het   <- 5.0    # Escenario B: parte heterocedástica

# Configuración Stan
stan_chains  <- 4
stan_iter    <- 2000
stan_warmup  <- 1000

cat("========== CONFIGURACION ==========\n")
cat("  N_obs:       ", N_obs, "\n")
cat("  N_mc:        ", N_mc, "\n")
cat("  J_sch:       ", J_sch, "\n")
cat("  J_mun:       ", J_mun, "\n")
cat("  beta0_base:  ", beta0_base, "\n")
cat("  beta1_true:  ", beta1_true, "\n")
cat("  beta2_true:  ", beta2_true, "\n")
cat("  sd_sch_true: ", sd_sch_true, "\n")
cat("  sd_mun_true: ", sd_mun_true, "\n")
cat("  Escenario A: sigma_error =", sigma_error, "\n")
cat("  Escenario B: sigma_base =", sigma_base, ", delta =", delta_het, "\n")
cat("  Cuantiles:   ", taus, "\n")
cat("  Stan:        ", stan_chains, "cadenas x", stan_iter, "iter\n\n")

# ==============================================================================
# 5. ESCENARIO A: HOMOCEDÁSTICO
# ==============================================================================
cat("##############################################################\n")
cat("#            ESCENARIO A: HOMOCEDÁSTICO                      #\n")
cat("##############################################################\n\n")

# Métricas: [replica, tau, metrica]
# 15 columnas: b0/b1/b2 x {em, hmc, rq} + sd_sch/sd_mun x {em, hmc}
#              + b0_cov x {em, hmc} + sigma x {em, hmc} + tiempo x {em, hmc}
metric_names_A <- c(
  "b0_em", "b1_em", "b2_em", "sd_sch_em", "sd_mun_em",
  "b0_hmc", "b1_hmc", "b2_hmc", "sd_sch_hmc", "sd_mun_hmc",
  "b0_rq", "b1_rq", "b2_rq",
  "b0_cov_em", "b0_cov_hmc",
  "b1_cov_em", "b1_cov_hmc",
  "b2_cov_em", "b2_cov_hmc",
  "sigma_em", "sigma_hmc",
  "time_em", "time_hmc"
)

mc_A <- array(NA, dim = c(N_mc, length(taus), length(metric_names_A)),
              dimnames = list(NULL, paste0("tau=", taus), metric_names_A))

for (mc in 1:N_mc) {
  set.seed(1000 + mc)
  cat(sprintf("\n=== Réplica MC %d/%d ===\n", mc, N_mc))

  # Generar datos
  school_idx <- sample(1:J_sch, N_obs, replace = TRUE)
  muni_idx   <- sample(1:J_mun, N_obs, replace = TRUE)
  x1 <- rnorm(N_obs)
  x2 <- rnorm(N_obs)
  u_sch <- rnorm(J_sch, 0, sd_sch_true)
  u_mun <- rnorm(J_mun, 0, sd_mun_true)

  eps <- rnorm(N_obs, 0, sigma_error)
  y <- beta0_base + beta1_true * x1 + beta2_true * x2 +
    u_sch[school_idx] + u_mun[muni_idx] + eps

  dat <- data.frame(y = y, x1 = x1, x2 = x2,
                    school_idx = school_idx, muni_idx = muni_idx)

  for (t_idx in seq_along(taus)) {
    tau <- taus[t_idx]
    true_p <- true_params_A(tau, beta0_base, beta1_true, beta2_true, sigma_error)
    cat(sprintf("\n  tau=%.2f (verdadero: b0=%.1f, b1=%.1f, b2=%.1f)\n",
                tau, true_p$beta0, true_p$beta1, true_p$beta2))

    # --- EM-INLA ---
    t0 <- proc.time()
    res_em <- tryCatch(
      em_inla_qr(dat, tau = tau, verbose = FALSE),
      error = function(e) { cat("  [!] EM error tau=", tau, ":", e$message, "\n"); NULL }
    )
    time_em <- (proc.time() - t0)["elapsed"]

    if (!is.null(res_em)) {
      mc_A[mc, t_idx, "b0_em"]     <- res_em$beta0_est
      mc_A[mc, t_idx, "b1_em"]     <- res_em$beta1_est
      mc_A[mc, t_idx, "b2_em"]     <- res_em$beta2_est
      mc_A[mc, t_idx, "sd_sch_em"] <- res_em$sd_sch
      mc_A[mc, t_idx, "sd_mun_em"] <- res_em$sd_mun
      mc_A[mc, t_idx, "sigma_em"]  <- res_em$sigma
      mc_A[mc, t_idx, "b0_cov_em"] <- (res_em$beta0_lo <= true_p$beta0 &
                                         true_p$beta0 <= res_em$beta0_hi)
      mc_A[mc, t_idx, "b1_cov_em"] <- (res_em$beta1_lo <= true_p$beta1 &
                                         true_p$beta1 <= res_em$beta1_hi)
      mc_A[mc, t_idx, "b2_cov_em"] <- (res_em$beta2_lo <= true_p$beta2 &
                                         true_p$beta2 <= res_em$beta2_hi)
      mc_A[mc, t_idx, "time_em"]   <- time_em
      cat(sprintf("    EM-INLA:  b0=%.1f b1=%.2f b2=%.2f (%.1fs)\n",
                  res_em$beta0_est, res_em$beta1_est, res_em$beta2_est, time_em))
    }

    # --- HMC/Stan ---
    t0 <- proc.time()
    res_hmc <- tryCatch(
      hmc_stan_qr(dat, tau = tau, stan_model = stan_model_compiled, verbose = FALSE,
                  n_chains = stan_chains, n_iter = stan_iter, n_warmup = stan_warmup),
      error = function(e) { cat("  [!] Stan error tau=", tau, ":", e$message, "\n"); NULL }
    )
    time_hmc <- (proc.time() - t0)["elapsed"]

    if (!is.null(res_hmc)) {
      mc_A[mc, t_idx, "b0_hmc"]     <- res_hmc$beta0_est
      mc_A[mc, t_idx, "b1_hmc"]     <- res_hmc$beta1_est
      mc_A[mc, t_idx, "b2_hmc"]     <- res_hmc$beta2_est
      mc_A[mc, t_idx, "sd_sch_hmc"] <- res_hmc$sd_sch
      mc_A[mc, t_idx, "sd_mun_hmc"] <- res_hmc$sd_mun
      mc_A[mc, t_idx, "sigma_hmc"]  <- res_hmc$sigma
      mc_A[mc, t_idx, "b0_cov_hmc"] <- (res_hmc$beta0_lo <= true_p$beta0 &
                                          true_p$beta0 <= res_hmc$beta0_hi)
      mc_A[mc, t_idx, "b1_cov_hmc"] <- (res_hmc$beta1_lo <= true_p$beta1 &
                                          true_p$beta1 <= res_hmc$beta1_hi)
      mc_A[mc, t_idx, "b2_cov_hmc"] <- (res_hmc$beta2_lo <= true_p$beta2 &
                                          true_p$beta2 <= res_hmc$beta2_hi)
      mc_A[mc, t_idx, "time_hmc"]   <- time_hmc
      cat(sprintf("    HMC/Stan: b0=%.1f b1=%.2f b2=%.2f (%.1fs) Rhat=%.3f\n",
                  res_hmc$beta0_est, res_hmc$beta1_est, res_hmc$beta2_est,
                  time_hmc, res_hmc$rhat_max))
    }

    # --- quantreg::rq (benchmark sin efectos aleatorios) ---
    fit_rq <- rq(y ~ x1 + x2, data = dat, tau = tau)
    mc_A[mc, t_idx, "b0_rq"] <- coef(fit_rq)["(Intercept)"]
    mc_A[mc, t_idx, "b1_rq"] <- coef(fit_rq)["x1"]
    mc_A[mc, t_idx, "b2_rq"] <- coef(fit_rq)["x2"]
    cat(sprintf("    rq:       b0=%.1f b1=%.2f b2=%.2f\n",
                coef(fit_rq)["(Intercept)"], coef(fit_rq)["x1"], coef(fit_rq)["x2"]))
  }
}

# ==============================================================================
# TABLAS RESUMEN ESCENARIO A
# ==============================================================================

# Helper para imprimir tabla comparativa
print_comparison_table <- function(mc_arr, taus, param_name, true_fn,
                                   em_col, hmc_col, rq_col = NULL,
                                   cov_em_col = NULL, cov_hmc_col = NULL) {
  has_rq  <- !is.null(rq_col)
  has_cov <- !is.null(cov_em_col)

  header <- sprintf("%-5s | %8s | %8s %8s", "tau", "Real", "EM-INLA", "HMC")
  header <- paste0(header, if(has_rq) sprintf(" %8s", "rq") else "")
  header <- paste0(header, " | %8s %8s")
  header <- paste0(header, if(has_rq) sprintf(" %8s", "RMSE_rq") else "")
  if (has_cov) header <- paste0(header, " | %6s %6s")

  if (has_rq && has_cov) {
    cat(sprintf("%-5s | %8s | %8s %8s %8s | %8s %8s %8s | %6s %6s\n",
                "tau", "Real", "EM-INLA", "HMC", "rq",
                "RMSE_EM", "RMSE_HMC", "RMSE_rq", "Cob_EM", "Cob_HMC"))
  } else if (has_rq) {
    cat(sprintf("%-5s | %8s | %8s %8s %8s | %8s %8s %8s\n",
                "tau", "Real", "EM-INLA", "HMC", "rq",
                "RMSE_EM", "RMSE_HMC", "RMSE_rq"))
  } else if (has_cov) {
    cat(sprintf("%-5s | %8s | %8s %8s | %8s %8s | %6s %6s\n",
                "tau", "Real", "EM-INLA", "HMC",
                "RMSE_EM", "RMSE_HMC", "Cob_EM", "Cob_HMC"))
  } else {
    cat(sprintf("%-5s | %8s | %8s %8s | %8s %8s\n",
                "tau", "Real", "EM-INLA", "HMC", "RMSE_EM", "RMSE_HMC"))
  }

  width <- if(has_rq && has_cov) 95 else if(has_rq || has_cov) 80 else 65
  cat(paste(rep("-", width), collapse = ""), "\n")

  for (t_idx in seq_along(taus)) {
    tau_val <- taus[t_idx]
    true_val <- true_fn(tau_val)

    mean_em  <- mean(mc_arr[, t_idx, em_col], na.rm = TRUE)
    mean_hmc <- mean(mc_arr[, t_idx, hmc_col], na.rm = TRUE)
    rmse_em  <- sqrt(mean((mc_arr[, t_idx, em_col]  - true_val)^2, na.rm = TRUE))
    rmse_hmc <- sqrt(mean((mc_arr[, t_idx, hmc_col] - true_val)^2, na.rm = TRUE))

    line <- sprintf("%5.2f | %8.2f | %8.2f %8.2f", tau_val, true_val, mean_em, mean_hmc)

    if (has_rq) {
      mean_rq <- mean(mc_arr[, t_idx, rq_col], na.rm = TRUE)
      rmse_rq <- sqrt(mean((mc_arr[, t_idx, rq_col] - true_val)^2, na.rm = TRUE))
      line <- paste0(line, sprintf(" %8.2f | %8.2f %8.2f %8.2f", mean_rq, rmse_em, rmse_hmc, rmse_rq))
    } else {
      line <- paste0(line, sprintf(" | %8.2f %8.2f", rmse_em, rmse_hmc))
    }

    if (has_cov) {
      cov_em  <- mean(mc_arr[, t_idx, cov_em_col], na.rm = TRUE)
      cov_hmc <- mean(mc_arr[, t_idx, cov_hmc_col], na.rm = TRUE)
      line <- paste0(line, sprintf(" | %5.1f%% %5.1f%%", cov_em * 100, cov_hmc * 100))
    }

    cat(line, "\n")
  }
}

# --- TABLA A1: Intercepto ---
cat("\n\n")
cat("================================================================================\n")
cat("  ESCENARIO A — INTERCEPTO (beta0)\n")
cat("  beta0(tau) = 250 + qnorm(tau)*15\n")
cat(sprintf("  %d réplicas MC, N=%d, J_sch=%d, J_mun=%d\n", N_mc, N_obs, J_sch, J_mun))
cat("================================================================================\n")
print_comparison_table(
  mc_A, taus, "beta0",
  true_fn = function(tau) true_params_A(tau, beta0_base, beta1_true, beta2_true, sigma_error)$beta0,
  em_col = "b0_em", hmc_col = "b0_hmc", rq_col = "b0_rq",
  cov_em_col = "b0_cov_em", cov_hmc_col = "b0_cov_hmc"
)
cat("================================================================================\n")

# --- TABLA A2: Pendiente beta1 ---
cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO A — PENDIENTE beta1 (constante = 10)\n")
cat("================================================================================\n")
print_comparison_table(
  mc_A, taus, "beta1",
  true_fn = function(tau) beta1_true,
  em_col = "b1_em", hmc_col = "b1_hmc", rq_col = "b1_rq",
  cov_em_col = "b1_cov_em", cov_hmc_col = "b1_cov_hmc"
)
cat("================================================================================\n")

# --- TABLA A3: Pendiente beta2 ---
cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO A — PENDIENTE beta2 (constante = -5)\n")
cat("================================================================================\n")
print_comparison_table(
  mc_A, taus, "beta2",
  true_fn = function(tau) beta2_true,
  em_col = "b2_em", hmc_col = "b2_hmc", rq_col = "b2_rq",
  cov_em_col = "b2_cov_em", cov_hmc_col = "b2_cov_hmc"
)
cat("================================================================================\n")

# --- TABLA A4: Componentes de varianza ---
cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO A — COMPONENTES DE VARIANZA\n")
cat(sprintf("  Verdaderos: SD_sch=%.1f, SD_mun=%.1f\n", sd_sch_true, sd_mun_true))
cat("================================================================================\n")
cat(sprintf("%-5s | %8s %8s | %8s %8s | %8s %8s\n",
            "tau", "SDsch_EM", "SDmun_EM", "SDsch_HMC", "SDmun_HMC", "sig_EM", "sig_HMC"))
cat(paste(rep("-", 70), collapse = ""), "\n")

for (t_idx in seq_along(taus)) {
  tau <- taus[t_idx]
  cat(sprintf("%5.2f | %8.2f %8.2f | %8.2f %8.2f | %8.2f %8.2f\n",
              tau,
              mean(mc_A[, t_idx, "sd_sch_em"], na.rm = TRUE),
              mean(mc_A[, t_idx, "sd_mun_em"], na.rm = TRUE),
              mean(mc_A[, t_idx, "sd_sch_hmc"], na.rm = TRUE),
              mean(mc_A[, t_idx, "sd_mun_hmc"], na.rm = TRUE),
              mean(mc_A[, t_idx, "sigma_em"], na.rm = TRUE),
              mean(mc_A[, t_idx, "sigma_hmc"], na.rm = TRUE)))
}
cat(paste(rep("-", 70), collapse = ""), "\n")
cat(sprintf("Real  | %8.1f %8.1f |\n", sd_sch_true, sd_mun_true))
cat("================================================================================\n")

# --- TABLA A5: Tiempo de ejecución ---
cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO A — TIEMPO DE EJECUCIÓN (segundos)\n")
cat("================================================================================\n")
cat(sprintf("%-5s | %10s %10s | %10s\n", "tau", "EM-INLA", "HMC/Stan", "Ratio"))
cat(paste(rep("-", 45), collapse = ""), "\n")

for (t_idx in seq_along(taus)) {
  tau <- taus[t_idx]
  t_em  <- mean(mc_A[, t_idx, "time_em"], na.rm = TRUE)
  t_hmc <- mean(mc_A[, t_idx, "time_hmc"], na.rm = TRUE)
  cat(sprintf("%5.2f | %10.1f %10.1f | %10.1fx\n",
              tau, t_em, t_hmc, t_hmc / t_em))
}
cat("================================================================================\n")

# ==============================================================================
# 6. ESCENARIO B: HETEROCEDÁSTICO
# ==============================================================================
cat("\n\n")
cat("##############################################################\n")
cat("#          ESCENARIO B: HETEROCEDÁSTICO                      #\n")
cat("#  Var(eps|x1) = (sigma_base + delta*x1)^2                   #\n")
cat("#  La pendiente de x1 CAMBIA por cuantil                     #\n")
cat("##############################################################\n\n")

metric_names_B <- c(
  "b0_em", "b1_em", "b2_em", "sd_sch_em", "sd_mun_em",
  "b0_hmc", "b1_hmc", "b2_hmc", "sd_sch_hmc", "sd_mun_hmc",
  "b0_rq", "b1_rq", "b2_rq",
  "b0_cov_em", "b0_cov_hmc",
  "b1_cov_em", "b1_cov_hmc",
  "b2_cov_em", "b2_cov_hmc",
  "time_em", "time_hmc"
)

mc_B <- array(NA, dim = c(N_mc, length(taus), length(metric_names_B)),
              dimnames = list(NULL, paste0("tau=", taus), metric_names_B))

for (mc in 1:N_mc) {
  set.seed(2000 + mc)
  cat(sprintf("\n=== Réplica MC %d/%d ===\n", mc, N_mc))

  school_idx <- sample(1:J_sch, N_obs, replace = TRUE)
  muni_idx   <- sample(1:J_mun, N_obs, replace = TRUE)
  x1 <- rnorm(N_obs)
  x2 <- rnorm(N_obs)
  u_sch <- rnorm(J_sch, 0, sd_sch_true)
  u_mun <- rnorm(J_mun, 0, sd_mun_true)

  sd_het <- abs(sigma_base + delta_het * x1)
  eps <- rnorm(N_obs, 0, sd_het)
  y <- beta0_base + beta1_true * x1 + beta2_true * x2 +
    u_sch[school_idx] + u_mun[muni_idx] + eps

  dat <- data.frame(y = y, x1 = x1, x2 = x2,
                    school_idx = school_idx, muni_idx = muni_idx)

  for (t_idx in seq_along(taus)) {
    tau <- taus[t_idx]
    true_p <- true_params_B(tau, beta0_base, beta1_true, beta2_true,
                            sigma_base, delta_het)
    cat(sprintf("\n  tau=%.2f (verdadero: b0=%.1f, b1=%.1f, b2=%.1f)\n",
                tau, true_p$beta0, true_p$beta1, true_p$beta2))

    # --- EM-INLA ---
    t0 <- proc.time()
    res_em <- tryCatch(
      em_inla_qr(dat, tau = tau, verbose = FALSE),
      error = function(e) { cat("  [!] EM error tau=", tau, "\n"); NULL }
    )
    time_em <- (proc.time() - t0)["elapsed"]

    if (!is.null(res_em)) {
      mc_B[mc, t_idx, "b0_em"]     <- res_em$beta0_est
      mc_B[mc, t_idx, "b1_em"]     <- res_em$beta1_est
      mc_B[mc, t_idx, "b2_em"]     <- res_em$beta2_est
      mc_B[mc, t_idx, "sd_sch_em"] <- res_em$sd_sch
      mc_B[mc, t_idx, "sd_mun_em"] <- res_em$sd_mun
      mc_B[mc, t_idx, "b0_cov_em"] <- (res_em$beta0_lo <= true_p$beta0 &
                                         true_p$beta0 <= res_em$beta0_hi)
      mc_B[mc, t_idx, "b1_cov_em"] <- (res_em$beta1_lo <= true_p$beta1 &
                                         true_p$beta1 <= res_em$beta1_hi)
      mc_B[mc, t_idx, "b2_cov_em"] <- (res_em$beta2_lo <= true_p$beta2 &
                                         true_p$beta2 <= res_em$beta2_hi)
      mc_B[mc, t_idx, "time_em"]   <- time_em
      cat(sprintf("    EM-INLA:  b0=%.1f b1=%.2f b2=%.2f (%.1fs)\n",
                  res_em$beta0_est, res_em$beta1_est, res_em$beta2_est, time_em))
    }

    # --- HMC/Stan ---
    t0 <- proc.time()
    res_hmc <- tryCatch(
      hmc_stan_qr(dat, tau = tau, stan_model = stan_model_compiled, verbose = FALSE,
                  n_chains = stan_chains, n_iter = stan_iter, n_warmup = stan_warmup),
      error = function(e) { cat("  [!] Stan error tau=", tau, ":", e$message, "\n"); NULL }
    )
    time_hmc <- (proc.time() - t0)["elapsed"]

    if (!is.null(res_hmc)) {
      mc_B[mc, t_idx, "b0_hmc"]     <- res_hmc$beta0_est
      mc_B[mc, t_idx, "b1_hmc"]     <- res_hmc$beta1_est
      mc_B[mc, t_idx, "b2_hmc"]     <- res_hmc$beta2_est
      mc_B[mc, t_idx, "sd_sch_hmc"] <- res_hmc$sd_sch
      mc_B[mc, t_idx, "sd_mun_hmc"] <- res_hmc$sd_mun
      mc_B[mc, t_idx, "b0_cov_hmc"] <- (res_hmc$beta0_lo <= true_p$beta0 &
                                          true_p$beta0 <= res_hmc$beta0_hi)
      mc_B[mc, t_idx, "b1_cov_hmc"] <- (res_hmc$beta1_lo <= true_p$beta1 &
                                          true_p$beta1 <= res_hmc$beta1_hi)
      mc_B[mc, t_idx, "b2_cov_hmc"] <- (res_hmc$beta2_lo <= true_p$beta2 &
                                          true_p$beta2 <= res_hmc$beta2_hi)
      mc_B[mc, t_idx, "time_hmc"]   <- time_hmc
      cat(sprintf("    HMC/Stan: b0=%.1f b1=%.2f b2=%.2f (%.1fs) Rhat=%.3f\n",
                  res_hmc$beta0_est, res_hmc$beta1_est, res_hmc$beta2_est,
                  time_hmc, res_hmc$rhat_max))
    }

    # --- rq ---
    fit_rq <- rq(y ~ x1 + x2, data = dat, tau = tau)
    mc_B[mc, t_idx, "b0_rq"] <- coef(fit_rq)["(Intercept)"]
    mc_B[mc, t_idx, "b1_rq"] <- coef(fit_rq)["x1"]
    mc_B[mc, t_idx, "b2_rq"] <- coef(fit_rq)["x2"]
  }
}

# --- TABLAS RESUMEN ESCENARIO B ---

cat("\n\n")
cat("================================================================================\n")
cat("  ESCENARIO B — INTERCEPTO (beta0)\n")
cat("  beta0(tau) = 250 + qnorm(tau)*10\n")
cat(sprintf("  %d réplicas MC, N=%d\n", N_mc, N_obs))
cat("================================================================================\n")
print_comparison_table(
  mc_B, taus, "beta0",
  true_fn = function(tau) true_params_B(tau, beta0_base, beta1_true, beta2_true, sigma_base, delta_het)$beta0,
  em_col = "b0_em", hmc_col = "b0_hmc", rq_col = "b0_rq",
  cov_em_col = "b0_cov_em", cov_hmc_col = "b0_cov_hmc"
)
cat("================================================================================\n")

cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO B — PENDIENTE beta1 (CAMBIA por cuantil)\n")
cat("  beta1(tau) = 10 + qnorm(tau)*5\n")
cat("================================================================================\n")
print_comparison_table(
  mc_B, taus, "beta1",
  true_fn = function(tau) true_params_B(tau, beta0_base, beta1_true, beta2_true, sigma_base, delta_het)$beta1,
  em_col = "b1_em", hmc_col = "b1_hmc", rq_col = "b1_rq",
  cov_em_col = "b1_cov_em", cov_hmc_col = "b1_cov_hmc"
)
cat("================================================================================\n")

cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO B — PENDIENTE beta2 (constante = -5)\n")
cat("================================================================================\n")
print_comparison_table(
  mc_B, taus, "beta2",
  true_fn = function(tau) beta2_true,
  em_col = "b2_em", hmc_col = "b2_hmc", rq_col = "b2_rq",
  cov_em_col = "b2_cov_em", cov_hmc_col = "b2_cov_hmc"
)
cat("================================================================================\n")

# --- Componentes de varianza Escenario B ---
cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO B — COMPONENTES DE VARIANZA\n")
cat(sprintf("  Verdaderos: SD_sch=%.1f, SD_mun=%.1f\n", sd_sch_true, sd_mun_true))
cat("================================================================================\n")
cat(sprintf("%-5s | %8s %8s | %8s %8s\n",
            "tau", "SDsch_EM", "SDmun_EM", "SDsch_HMC", "SDmun_HMC"))
cat(paste(rep("-", 50), collapse = ""), "\n")

for (t_idx in seq_along(taus)) {
  tau <- taus[t_idx]
  cat(sprintf("%5.2f | %8.2f %8.2f | %8.2f %8.2f\n",
              tau,
              mean(mc_B[, t_idx, "sd_sch_em"], na.rm = TRUE),
              mean(mc_B[, t_idx, "sd_mun_em"], na.rm = TRUE),
              mean(mc_B[, t_idx, "sd_sch_hmc"], na.rm = TRUE),
              mean(mc_B[, t_idx, "sd_mun_hmc"], na.rm = TRUE)))
}
cat(paste(rep("-", 50), collapse = ""), "\n")
cat(sprintf("Real  | %8.1f %8.1f |\n", sd_sch_true, sd_mun_true))
cat("================================================================================\n")

# --- Tiempo Escenario B ---
cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO B — TIEMPO DE EJECUCIÓN (segundos)\n")
cat("================================================================================\n")
cat(sprintf("%-5s | %10s %10s | %10s\n", "tau", "EM-INLA", "HMC/Stan", "Ratio"))
cat(paste(rep("-", 45), collapse = ""), "\n")

for (t_idx in seq_along(taus)) {
  tau <- taus[t_idx]
  t_em  <- mean(mc_B[, t_idx, "time_em"], na.rm = TRUE)
  t_hmc <- mean(mc_B[, t_idx, "time_hmc"], na.rm = TRUE)
  cat(sprintf("%5.2f | %10.1f %10.1f | %10.1fx\n",
              tau, t_em, t_hmc, t_hmc / t_em))
}
cat("================================================================================\n")

# ==============================================================================
# 7. GUARDAR RESULTADOS
# ==============================================================================
save(mc_A, mc_B, taus, N_mc, N_obs,
     beta0_base, beta1_true, beta2_true,
     sigma_error, sigma_base, delta_het,
     sd_sch_true, sd_mun_true,
     stan_chains, stan_iter, stan_warmup,
     file = "archivo/resultados_simulacion_em_vs_hmc.RData")
cat("\n>>> Resultados guardados: archivo/resultados_simulacion_em_vs_hmc.RData\n")
