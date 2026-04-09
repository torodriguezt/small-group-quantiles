# ==============================================================================
# ESTUDIO DE SIMULACIÓN: EM-INLA PARA REGRESIÓN CUANTÍLICA JERÁRQUICA
#
# Dos escenarios sobre UN SOLO dataset cada uno, 5 cuantiles:
#   A) Homocedástico: eps ~ N(0, sigma^2)
#      - Solo el intercepto cambia por cuantil
#      - Pendientes constantes
#   B) Heterocedástico: eps ~ N(0, (sigma_base + delta*x1)^2)
#      - El intercepto Y las pendientes cambian por cuantil
#      - Esto es lo que motiva la regresión cuantílica
#
# Comparación con quantreg::rq() como benchmark frecuentista
# Réplicas Monte Carlo para sesgo, RMSE y cobertura
# ==============================================================================
library(INLA)
library(quantreg)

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
  list(
    beta0_est = fixed["(Intercept)", "mean"],
    beta0_lo  = fixed["(Intercept)", "0.025quant"],
    beta0_hi  = fixed["(Intercept)", "0.975quant"],
    beta1_est = fixed["x1", "mean"],
    beta1_lo  = fixed["x1", "0.025quant"],
    beta1_hi  = fixed["x1", "0.975quant"],
    beta2_est = fixed["x2", "mean"],
    beta2_lo  = fixed["x2", "0.025quant"],
    beta2_hi  = fixed["x2", "0.975quant"],
    sigma     = sigma_est,
    sd_sch    = sqrt(1/prec_school),
    sd_mun    = sqrt(1/prec_muni),
    n_iter    = iter
  )
}

# ==============================================================================
# 2. FUNCIÓN PARA CALCULAR CUANTILES VERDADEROS
# ==============================================================================

# Escenario A (homocedástico): Q_tau(y|x) = beta0 + qnorm(tau)*sigma + beta1*x1 + beta2*x2
true_params_A <- function(tau, beta0, beta1, beta2, sigma) {
  list(
    beta0 = beta0 + qnorm(tau) * sigma,
    beta1 = beta1,
    beta2 = beta2
  )
}

# Escenario B (heterocedástico): eps ~ N(0, (sigma_base + delta*x1)^2)
# Q_tau(y|x) = beta0 + qnorm(tau)*sigma_base + (beta1 + qnorm(tau)*delta)*x1 + beta2*x2
true_params_B <- function(tau, beta0, beta1, beta2, sigma_base, delta) {
  list(
    beta0 = beta0 + qnorm(tau) * sigma_base,
    beta1 = beta1 + qnorm(tau) * delta,
    beta2 = beta2
  )
}

# ==============================================================================
# 3. PARÁMETROS GLOBALES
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
cat("  Cuantiles:   ", taus, "\n\n")

# ==============================================================================
# 4. ESCENARIO A: HOMOCEDÁSTICO (errores normales, varianza constante)
# ==============================================================================
cat("##############################################################\n")
cat("#            ESCENARIO A: HOMOCEDÁSTICO                      #\n")
cat("##############################################################\n\n")

# Almacenar resultados: [replica, tau, metrica]
mc_A <- array(NA, dim = c(N_mc, length(taus), 10),
              dimnames = list(NULL, paste0("tau=", taus),
                              c("b0_em", "b1_em", "b2_em", "sd_sch_em", "sd_mun_em",
                                "b0_rq", "b1_rq", "b2_rq",
                                "b0_cov", "sigma_em")))

for (mc in 1:N_mc) {
  set.seed(1000 + mc)
  cat(sprintf("\n--- Réplica MC %d/%d ---\n", mc, N_mc))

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

    # EM-INLA
    res_em <- tryCatch(
      em_inla_qr(dat, tau = tau, verbose = FALSE),
      error = function(e) { cat("  [!] EM error tau=", tau, "\n"); NULL }
    )

    if (!is.null(res_em)) {
      mc_A[mc, t_idx, "b0_em"]     <- res_em$beta0_est
      mc_A[mc, t_idx, "b1_em"]     <- res_em$beta1_est
      mc_A[mc, t_idx, "b2_em"]     <- res_em$beta2_est
      mc_A[mc, t_idx, "sd_sch_em"] <- res_em$sd_sch
      mc_A[mc, t_idx, "sd_mun_em"] <- res_em$sd_mun
      mc_A[mc, t_idx, "sigma_em"]  <- res_em$sigma
      mc_A[mc, t_idx, "b0_cov"]    <- (res_em$beta0_lo <= true_p$beta0 &
                                        true_p$beta0 <= res_em$beta0_hi)
    }

    # quantreg::rq (sin efectos aleatorios, como benchmark)
    fit_rq <- rq(y ~ x1 + x2, data = dat, tau = tau)
    mc_A[mc, t_idx, "b0_rq"] <- coef(fit_rq)["(Intercept)"]
    mc_A[mc, t_idx, "b1_rq"] <- coef(fit_rq)["x1"]
    mc_A[mc, t_idx, "b2_rq"] <- coef(fit_rq)["x2"]

    cat(sprintf("  tau=%.2f: b0_em=%.1f (true=%.1f) | rq=%.1f\n",
                tau, mc_A[mc, t_idx, "b0_em"], true_p$beta0,
                mc_A[mc, t_idx, "b0_rq"]))
  }
}

# --- Tablas resumen Escenario A ---

# TABLA A1: Intercepto (beta0)
cat("\n\n")
cat("================================================================================\n")
cat("  ESCENARIO A — INTERCEPTO (beta0)\n")
cat("  beta0(tau) = 250 + qnorm(tau)*15\n")
cat(sprintf("  %d réplicas MC, N=%d, J_sch=%d, J_mun=%d\n", N_mc, N_obs, J_sch, J_mun))
cat("================================================================================\n")
cat(sprintf("%-5s | %10s | %10s %10s | %10s %10s | %6s\n",
            "tau", "Real", "Media_EM", "Media_QR", "RMSE_EM", "RMSE_QR", "Cob_EM"))
cat(paste(rep("-", 75), collapse = ""), "\n")

for (t_idx in seq_along(taus)) {
  tau <- taus[t_idx]
  true_p <- true_params_A(tau, beta0_base, beta1_true, beta2_true, sigma_error)

  mean_em <- mean(mc_A[, t_idx, "b0_em"], na.rm = TRUE)
  mean_rq <- mean(mc_A[, t_idx, "b0_rq"], na.rm = TRUE)
  rmse_em <- sqrt(mean((mc_A[, t_idx, "b0_em"] - true_p$beta0)^2, na.rm = TRUE))
  rmse_rq <- sqrt(mean((mc_A[, t_idx, "b0_rq"] - true_p$beta0)^2, na.rm = TRUE))
  cov_em  <- mean(mc_A[, t_idx, "b0_cov"], na.rm = TRUE)

  cat(sprintf("%5.2f | %10.2f | %10.2f %10.2f | %10.2f %10.2f | %5.1f%%\n",
              tau, true_p$beta0, mean_em, mean_rq, rmse_em, rmse_rq, cov_em * 100))
}
cat("================================================================================\n")

# TABLA A2: Pendientes (beta1, beta2)
cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO A — PENDIENTES (constantes: beta1=10, beta2=-5)\n")
cat("================================================================================\n")
cat(sprintf("%-5s | %8s %8s %8s %8s | %8s %8s %8s %8s\n",
            "tau", "b1_EM", "b1_QR", "b2_EM", "b2_QR",
            "RMSE1_EM", "RMSE1_QR", "RMSE2_EM", "RMSE2_QR"))
cat(paste(rep("-", 85), collapse = ""), "\n")

for (t_idx in seq_along(taus)) {
  tau <- taus[t_idx]

  mean_b1_em <- mean(mc_A[, t_idx, "b1_em"], na.rm = TRUE)
  mean_b1_rq <- mean(mc_A[, t_idx, "b1_rq"], na.rm = TRUE)
  mean_b2_em <- mean(mc_A[, t_idx, "b2_em"], na.rm = TRUE)
  mean_b2_rq <- mean(mc_A[, t_idx, "b2_rq"], na.rm = TRUE)
  rmse_b1_em <- sqrt(mean((mc_A[, t_idx, "b1_em"] - beta1_true)^2, na.rm = TRUE))
  rmse_b1_rq <- sqrt(mean((mc_A[, t_idx, "b1_rq"] - beta1_true)^2, na.rm = TRUE))
  rmse_b2_em <- sqrt(mean((mc_A[, t_idx, "b2_em"] - beta2_true)^2, na.rm = TRUE))
  rmse_b2_rq <- sqrt(mean((mc_A[, t_idx, "b2_rq"] - beta2_true)^2, na.rm = TRUE))

  cat(sprintf("%5.2f | %8.2f %8.2f %8.2f %8.2f | %8.2f %8.2f %8.2f %8.2f\n",
              tau, mean_b1_em, mean_b1_rq, mean_b2_em, mean_b2_rq,
              rmse_b1_em, rmse_b1_rq, rmse_b2_em, rmse_b2_rq))
}
cat(paste(rep("-", 85), collapse = ""), "\n")
cat(sprintf("Real  | %8.2f %8s %8.2f %8s |\n", beta1_true, "", beta2_true, ""))
cat("================================================================================\n")

# TABLA A3: Componentes de varianza
cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO A — COMPONENTES DE VARIANZA (solo EM-INLA)\n")
cat(sprintf("  Verdaderos: SD_sch=%.1f, SD_mun=%.1f\n", sd_sch_true, sd_mun_true))
cat("================================================================================\n")
cat(sprintf("%-5s | %10s %10s | %10s %10s\n",
            "tau", "SD_sch", "SD_mun", "sigma_ALD", "Iters"))
cat(paste(rep("-", 55), collapse = ""), "\n")

for (t_idx in seq_along(taus)) {
  tau <- taus[t_idx]
  sd_sch_m <- mean(mc_A[, t_idx, "sd_sch_em"], na.rm = TRUE)
  sd_mun_m <- mean(mc_A[, t_idx, "sd_mun_em"], na.rm = TRUE)
  sigma_m  <- mean(mc_A[, t_idx, "sigma_em"], na.rm = TRUE)

  cat(sprintf("%5.2f | %10.2f %10.2f | %10.2f\n",
              tau, sd_sch_m, sd_mun_m, sigma_m))
}
cat(paste(rep("-", 55), collapse = ""), "\n")
cat(sprintf("Real  | %10.1f %10.1f |\n", sd_sch_true, sd_mun_true))
cat("================================================================================\n")

# ==============================================================================
# 5. ESCENARIO B: HETEROCEDÁSTICO (varianza depende de x1)
# ==============================================================================
cat("\n\n")
cat("##############################################################\n")
cat("#          ESCENARIO B: HETEROCEDÁSTICO                      #\n")
cat("#  Var(eps|x1) = (sigma_base + delta*x1)^2                   #\n")
cat("#  La pendiente de x1 CAMBIA por cuantil                     #\n")
cat("##############################################################\n\n")

mc_B <- array(NA, dim = c(N_mc, length(taus), 8),
              dimnames = list(NULL, paste0("tau=", taus),
                              c("b0_em", "b1_em", "b2_em", "sd_sch_em", "sd_mun_em",
                                "b0_rq", "b1_rq", "b2_rq")))

for (mc in 1:N_mc) {
  set.seed(2000 + mc)
  cat(sprintf("\n--- Réplica MC %d/%d ---\n", mc, N_mc))

  school_idx <- sample(1:J_sch, N_obs, replace = TRUE)
  muni_idx   <- sample(1:J_mun, N_obs, replace = TRUE)
  x1 <- rnorm(N_obs)
  x2 <- rnorm(N_obs)
  u_sch <- rnorm(J_sch, 0, sd_sch_true)
  u_mun <- rnorm(J_mun, 0, sd_mun_true)

  # Error heterocedástico: SD = sigma_base + delta * x1
  # Usar abs() para evitar SD negativas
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

    # EM-INLA
    res_em <- tryCatch(
      em_inla_qr(dat, tau = tau, verbose = FALSE),
      error = function(e) { cat("  [!] EM error tau=", tau, "\n"); NULL }
    )

    if (!is.null(res_em)) {
      mc_B[mc, t_idx, "b0_em"]     <- res_em$beta0_est
      mc_B[mc, t_idx, "b1_em"]     <- res_em$beta1_est
      mc_B[mc, t_idx, "b2_em"]     <- res_em$beta2_est
      mc_B[mc, t_idx, "sd_sch_em"] <- res_em$sd_sch
      mc_B[mc, t_idx, "sd_mun_em"] <- res_em$sd_mun
    }

    # rq
    fit_rq <- rq(y ~ x1 + x2, data = dat, tau = tau)
    mc_B[mc, t_idx, "b0_rq"] <- coef(fit_rq)["(Intercept)"]
    mc_B[mc, t_idx, "b1_rq"] <- coef(fit_rq)["x1"]
    mc_B[mc, t_idx, "b2_rq"] <- coef(fit_rq)["x2"]

    cat(sprintf("  tau=%.2f: b1_em=%.1f b1_rq=%.1f (true=%.1f)\n",
                tau, mc_B[mc, t_idx, "b1_em"],
                mc_B[mc, t_idx, "b1_rq"], true_p$beta1))
  }
}

# --- Tablas resumen Escenario B ---

# TABLA B1: Intercepto
cat("\n\n")
cat("================================================================================\n")
cat("  ESCENARIO B — INTERCEPTO (beta0)\n")
cat("  beta0(tau) = 250 + qnorm(tau)*10\n")
cat(sprintf("  %d réplicas MC, N=%d\n", N_mc, N_obs))
cat("================================================================================\n")
cat(sprintf("%-5s | %10s | %10s %10s | %10s %10s\n",
            "tau", "Real", "Media_EM", "Media_QR", "RMSE_EM", "RMSE_QR"))
cat(paste(rep("-", 65), collapse = ""), "\n")

for (t_idx in seq_along(taus)) {
  tau <- taus[t_idx]
  true_p <- true_params_B(tau, beta0_base, beta1_true, beta2_true,
                          sigma_base, delta_het)

  mean_em <- mean(mc_B[, t_idx, "b0_em"], na.rm = TRUE)
  mean_rq <- mean(mc_B[, t_idx, "b0_rq"], na.rm = TRUE)
  rmse_em <- sqrt(mean((mc_B[, t_idx, "b0_em"] - true_p$beta0)^2, na.rm = TRUE))
  rmse_rq <- sqrt(mean((mc_B[, t_idx, "b0_rq"] - true_p$beta0)^2, na.rm = TRUE))

  cat(sprintf("%5.2f | %10.2f | %10.2f %10.2f | %10.2f %10.2f\n",
              tau, true_p$beta0, mean_em, mean_rq, rmse_em, rmse_rq))
}
cat("================================================================================\n")

# TABLA B2: Pendiente beta1 (la que cambia)
cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO B — PENDIENTE beta1 (CAMBIA por cuantil)\n")
cat("  beta1(tau) = 10 + qnorm(tau)*5\n")
cat("================================================================================\n")
cat(sprintf("%-5s | %10s | %10s %10s | %10s %10s\n",
            "tau", "Real", "Media_EM", "Media_QR", "RMSE_EM", "RMSE_QR"))
cat(paste(rep("-", 65), collapse = ""), "\n")

for (t_idx in seq_along(taus)) {
  tau <- taus[t_idx]
  true_p <- true_params_B(tau, beta0_base, beta1_true, beta2_true,
                          sigma_base, delta_het)

  mean_em <- mean(mc_B[, t_idx, "b1_em"], na.rm = TRUE)
  mean_rq <- mean(mc_B[, t_idx, "b1_rq"], na.rm = TRUE)
  rmse_em <- sqrt(mean((mc_B[, t_idx, "b1_em"] - true_p$beta1)^2, na.rm = TRUE))
  rmse_rq <- sqrt(mean((mc_B[, t_idx, "b1_rq"] - true_p$beta1)^2, na.rm = TRUE))

  cat(sprintf("%5.2f | %10.2f | %10.2f %10.2f | %10.2f %10.2f\n",
              tau, true_p$beta1, mean_em, mean_rq, rmse_em, rmse_rq))
}
cat("================================================================================\n")

# TABLA B3: Pendiente beta2 (constante)
cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO B — PENDIENTE beta2 (constante = -5)\n")
cat("================================================================================\n")
cat(sprintf("%-5s | %10s | %10s %10s | %10s %10s\n",
            "tau", "Real", "Media_EM", "Media_QR", "RMSE_EM", "RMSE_QR"))
cat(paste(rep("-", 65), collapse = ""), "\n")

for (t_idx in seq_along(taus)) {
  tau <- taus[t_idx]

  mean_em <- mean(mc_B[, t_idx, "b2_em"], na.rm = TRUE)
  mean_rq <- mean(mc_B[, t_idx, "b2_rq"], na.rm = TRUE)
  rmse_em <- sqrt(mean((mc_B[, t_idx, "b2_em"] - beta2_true)^2, na.rm = TRUE))
  rmse_rq <- sqrt(mean((mc_B[, t_idx, "b2_rq"] - beta2_true)^2, na.rm = TRUE))

  cat(sprintf("%5.2f | %10.2f | %10.2f %10.2f | %10.2f %10.2f\n",
              tau, beta2_true, mean_em, mean_rq, rmse_em, rmse_rq))
}
cat("================================================================================\n")

# TABLA B4: Componentes de varianza
cat("\n")
cat("================================================================================\n")
cat("  ESCENARIO B — COMPONENTES DE VARIANZA (solo EM-INLA)\n")
cat(sprintf("  Verdaderos: SD_sch=%.1f, SD_mun=%.1f\n", sd_sch_true, sd_mun_true))
cat("================================================================================\n")
cat(sprintf("%-5s | %10s %10s\n", "tau", "SD_sch", "SD_mun"))
cat(paste(rep("-", 30), collapse = ""), "\n")

for (t_idx in seq_along(taus)) {
  tau <- taus[t_idx]
  sd_sch_m <- mean(mc_B[, t_idx, "sd_sch_em"], na.rm = TRUE)
  sd_mun_m <- mean(mc_B[, t_idx, "sd_mun_em"], na.rm = TRUE)

  cat(sprintf("%5.2f | %10.2f %10.2f\n", tau, sd_sch_m, sd_mun_m))
}
cat(paste(rep("-", 30), collapse = ""), "\n")
cat(sprintf("Real  | %10.1f %10.1f\n", sd_sch_true, sd_mun_true))
cat("================================================================================\n")

# ==============================================================================
# 6. GUARDAR
# ==============================================================================
save(mc_A, mc_B, taus, N_mc, N_obs,
     beta0_base, beta1_true, beta2_true,
     sigma_error, sigma_base, delta_het,
     sd_sch_true, sd_mun_true,
     file = "archivo/resultados_simulacion_v2.RData")
cat("\n>>> Resultados: archivo/resultados_simulacion_v2.RData\n")
