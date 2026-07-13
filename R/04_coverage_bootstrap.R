# Interval coverage: naive EM-INLA intervals vs the cluster (block) bootstrap.
# Config: N_MC=100, B=200, N=1000, J_sch=30, J_mun=10; bootstrap resamples the
# 30 schools. Everything is stored per scenario in .rds (MC beta_hat, bootstrap
# intervals, the full B x 3 bootstrap distribution, EM/bootstrap times, EM
# iterations) so any later analysis can be rebuilt without rerunning.

suppressPackageStartupMessages({
  library(INLA)
  library(parallel)
})

# Parameters
N_MC      <- 100L
B_BOOT    <- 200L
N_WORKERS <- 12L

TAUS  <- c(0.25, 0.50, 0.75)

N_OBS <- 1000L
J_SCH <- 30L
J_MUN <- 10L

BETA0_TRUE  <- 250.0
BETA1_TRUE  <- 10.0
BETA2_TRUE  <- -5.0
SD_SCH_TRUE <- 8.0
SD_MUN_TRUE <- 4.0
SIGMA_M1    <- 15.0
SCALE_M2    <- 3.0
SIGMA_BASE3 <- 10.0
DELTA_M3    <- 0.2
GAMMA0_M4   <- 2.0
GAMMA1_M4   <- 0.5

BOOT_LEVEL <- "school"

ESCENARIOS <- c("M1", "M2", "M3", "M4")
CKPT_DIR   <- "ckpt_cobertura_final"
dir.create(CKPT_DIR, showWarnings = FALSE)

cat("=================================================================\n")
cat("  ESTUDIO DEFINITIVO DE COBERTURA\n")
cat("=================================================================\n")
cat(sprintf("  N_MC=%d | B_BOOT=%d | Workers=%d\n", N_MC, B_BOOT, N_WORKERS))
cat(sprintf("  N=%d | J_sch=%d | J_mun=%d\n", N_OBS, J_SCH, J_MUN))
cat(sprintf("  Bootstrap level: %s\n", BOOT_LEVEL))
cat(sprintf("  Taus: %s\n", paste(TAUS, collapse=", ")))
cat(sprintf("  Escenarios: %s\n", paste(ESCENARIOS, collapse=", ")))
cat("  Guardando TODO (full_dist para cada MC) en .rds por escenario\n")
cat("=================================================================\n\n")

# Helpers
rald <- function(n, sigma, tau) {
  theta  <- (1 - 2*tau) / (tau*(1-tau))
  kappa2 <- 2 / (tau*(1-tau))
  v <- rexp(n, rate = 1/sigma)
  theta*v + sqrt(sigma*kappa2*v) * rnorm(n)
}

generate_data <- function(scenario, N, J_sch, J_mun) {
  school_to_muni <- sample(1:J_mun, J_sch, replace = TRUE)
  school_idx     <- sample(1:J_sch, N, replace = TRUE)
  muni_idx       <- school_to_muni[school_idx]
  x1 <- runif(N, 0, 2); x2 <- rnorm(N)
  u_sch <- rnorm(J_sch, 0, SD_SCH_TRUE)
  u_mun <- rnorm(J_mun, 0, SD_MUN_TRUE)
  if      (scenario == "M1") eps <- rnorm(N, 0, SIGMA_M1)
  else if (scenario == "M2") eps <- rt(N, df = 3) * SCALE_M2
  else if (scenario == "M3") eps <- rnorm(N, 0, SIGMA_BASE3 * (1 + DELTA_M3*x1))
  else if (scenario == "M4") eps <- rald(N, sigma = exp(GAMMA0_M4 + GAMMA1_M4*x1), tau = 0.5)
  y <- BETA0_TRUE + BETA1_TRUE*x1 + BETA2_TRUE*x2 +
    u_sch[school_idx] + u_mun[muni_idx] + eps
  data.frame(y=y, x1=x1, x2=x2, school_idx=school_idx, muni_idx=muni_idx)
}

get_true_betas <- function(scenario, tau) {
  b1 <- BETA1_TRUE; b2 <- BETA2_TRUE
  if (scenario == "M3") {
    b1 <- BETA1_TRUE + SIGMA_BASE3 * DELTA_M3 * qnorm(tau)
  } else if (scenario == "M4" && abs(tau - 0.5) > 1e-9) {
    b1 <- NA_real_
  }
  c(beta1 = b1, beta2 = b2)
}

pinball_loss <- function(y, q_hat, tau) {
  u <- y - q_hat
  mean(u * (tau - (u < 0)))
}

scenario_seed <- function(scenario) switch(scenario,
                                           "M1"=11000L, "M2"=22000L, "M3"=33000L, "M4"=44000L)

# Homoscedastic EM-INLA
em_inla_homo <- function(data, tau, max_iter=30, tol=1e-4) {
  theta  <- (1-2*tau)/(tau*(1-tau))
  kappa2 <- 2/(tau*(1-tau))
  
  fit0 <- tryCatch(
    inla(y ~ x1 + x2 +
           f(school_idx, model="iid") +
           f(muni_idx, model="iid"),
         data=data, family="gaussian",
         control.compute=list(config=FALSE), verbose=FALSE),
    error=function(e) NULL
  )
  if (is.null(fit0)) return(list(beta=rep(NA_real_,3), mu_hat=NULL, n_iter=NA_integer_))
  
  gamma    <- log(sqrt(1/fit0$summary.hyperpar[1,"mean"]))
  mu_est   <- fit0$summary.fitted.values$mean
  prec_sch <- 1/(15^2); prec_mun <- 1/(15^2)
  fit_em   <- NULL
  
  for (iter in seq_len(max_iter)) {
    sigma_i <- exp(gamma)
    if(!is.finite(sigma_i)) break
    res    <- data$y - mu_est
    chi_i  <- pmax(res^2/(kappa2*sigma_i), 1e-6)
    psi_i  <- pmax((theta^2/kappa2 + 2)/sigma_i, 1e-6)
    a_i    <- pmin(pmax(sqrt(psi_i/chi_i), 1e-6), 1e6)
    b_i    <- pmax(sqrt(chi_i/psi_i) + 1/psi_i, 1e-6)
    if(any(!is.finite(a_i)) || any(!is.finite(b_i))) break
    data$y_tilde   <- data$y - theta/a_i
    data$scale_vec <- a_i/(kappa2*sigma_i)
    fit_em <- tryCatch(
      inla(y_tilde ~ x1 + x2 +
             f(school_idx, model="iid",
               hyper=list(prec=list(initial=log(prec_sch), fixed=TRUE))) +
             f(muni_idx, model="iid",
               hyper=list(prec=list(initial=log(prec_mun), fixed=TRUE))),
           data=data, family="gaussian", scale=data$scale_vec,
           control.family=list(hyper=list(prec=list(initial=0, fixed=TRUE))),
           control.compute=list(config=FALSE), verbose=FALSE),
      error=function(e) NULL
    )
    if (is.null(fit_em)) break
    prec_sch <- 1/mean(fit_em$summary.random$school_idx$mean^2 +
                         fit_em$summary.random$school_idx$sd^2)
    prec_mun <- 1/mean(fit_em$summary.random$muni_idx$mean^2 +
                         fit_em$summary.random$muni_idx$sd^2)
    mu_new  <- fit_em$summary.fitted.values$mean
    res_new <- data$y - mu_new
    A_i <- pmax((res_new^2*a_i - 2*theta*res_new + theta^2*b_i)/(2*kappa2) + b_i, 1e-6)
    if(any(!is.finite(A_i))) break
    gamma_new  <- log(max((2/3)*mean(A_i), 1e-6))
    rel_change <- abs(gamma_new - gamma)/max(abs(gamma), 1e-6)
    gamma  <- gamma_new; mu_est <- mu_new
    if (rel_change < tol && iter > 2) break
  }
  
  if (!is.null(fit_em)) {
    fx <- fit_em$summary.fixed
    return(list(
      beta   = c(beta0=fx["(Intercept)","mean"],
                 beta1=fx["x1","mean"],
                 beta2=fx["x2","mean"]),
      mu_hat = mu_est,
      n_iter = iter
    ))
  }
  list(beta=rep(NA_real_,3), mu_hat=NULL, n_iter=NA_integer_)
}

# Block bootstrap
# Always returns full_dist (B x 3 matrix) with the B bootstrap estimates.
run_block_bootstrap <- function(data, tau, B, level="school") {
  cluster_col <- if (level=="school") "school_idx" else "muni_idx"
  cluster_ids <- unique(data[[cluster_col]])
  G_total     <- length(cluster_ids)
  boot_betas  <- matrix(NA_real_, nrow=B, ncol=3,
                        dimnames=list(NULL, c("beta0","beta1","beta2")))
  
  for (b in seq_len(B)) {
    cl_sample <- sample(cluster_ids, G_total, replace=TRUE)
    new_school <- integer(0); new_muni <- integer(0); orig_idx <- integer(0)
    for (k in seq_along(cl_sample)) {
      sel <- which(data[[cluster_col]] == cl_sample[k])
      orig_idx <- c(orig_idx, sel)
      if (level == "school") {
        new_school <- c(new_school, rep(k, length(sel)))
        new_muni   <- c(new_muni,   as.integer(data$muni_idx[sel]))
      } else {
        new_school <- c(new_school, as.integer(data$school_idx[sel]) + 1000L*k)
        new_muni   <- c(new_muni,   rep(k, length(sel)))
      }
    }
    boot_data <- data[orig_idx, ]
    boot_data$school_idx <- as.integer(as.factor(new_school))
    boot_data$muni_idx   <- as.integer(as.factor(new_muni))
    res_boot <- em_inla_homo(boot_data, tau, max_iter=30)
    if (!any(is.na(res_boot$beta))) boot_betas[b, ] <- res_boot$beta
  }
  
  boot_ok <- na.omit(boot_betas)
  n_ok    <- nrow(boot_ok)
  
  if(n_ok < 10) {
    return(list(
      ic_b1     = c(NA_real_, NA_real_),
      ic_b2     = c(NA_real_, NA_real_),
      sd_b1     = NA_real_,
      sd_b2     = NA_real_,
      n_boot_ok = n_ok,
      full_dist = boot_betas   # store anyway even if few are OK
    ))
  }
  
  list(
    ic_b1     = quantile(boot_ok[, "beta1"], probs=c(0.025, 0.975)),
    ic_b2     = quantile(boot_ok[, "beta2"], probs=c(0.025, 0.975)),
    sd_b1     = sd(boot_ok[, "beta1"]),
    sd_b2     = sd(boot_ok[, "beta2"]),
    n_boot_ok = n_ok,
    full_dist = boot_betas   # ALWAYS store the full distribution (B x 3)
  )
}

# 5. WORKER
worker_fn <- function(mc, scenario, n_obs, j_sch, j_mun, taus, B, boot_level) {
  set.seed(scenario_seed(scenario) + mc)
  dat <- generate_data(scenario, n_obs, j_sch, j_mun)
  
  res_taus <- list()
  for(t_val in taus) {
    t0   <- proc.time()
    fit  <- em_inla_homo(dat, t_val, max_iter=30)
    t_em <- as.numeric((proc.time()-t0)["elapsed"])
    
    pb_loss <- NA_real_
    if(!is.null(fit$mu_hat)) pb_loss <- pinball_loss(dat$y, fit$mu_hat, t_val)
    
    t0      <- proc.time()
    boot_res <- run_block_bootstrap(dat, t_val, B, level=boot_level)
    t_bt    <- as.numeric((proc.time()-t0)["elapsed"])
    
    res_taus[[as.character(t_val)]] <- list(
      # Point estimate
      beta_hat   = fit$beta,
      mu_hat     = fit$mu_hat,
      pinball    = pb_loss,
      n_iter     = fit$n_iter,
      # IC bootstrap
      ic_b1      = boot_res$ic_b1,
      ic_b2      = boot_res$ic_b2,
      sd_b1      = boot_res$sd_b1,
      sd_b2      = boot_res$sd_b2,
      n_boot_ok  = boot_res$n_boot_ok,
      # Full bootstrap distribution (B x 3) — for histograms and
      # any later analysis without rerunning the simulation
      full_dist  = boot_res$full_dist,
      # Tiempos
      time_em    = t_em,
      time_boot  = t_bt,
      time_total = t_em + t_bt
    )
  }
  list(mc=mc, scenario=scenario, res_taus=res_taus)
}

worker_chunk <- function(args) {
  tryCatch(
    worker_fn(args$mc, args$scenario, args$n_obs, args$j_sch, args$j_mun,
              args$taus, args$B, args$boot_level),
    error=function(e) {
      message(sprintf("MC=%d %s: %s", args$mc, args$scenario, e$message))
      NULL
    }
  )
}

# 6. CLUSTER
cat(sprintf(">>> Cluster con %d workers...\n", N_WORKERS))
cl <- makeCluster(N_WORKERS)
on.exit(stopCluster(cl), add=TRUE)
clusterSetRNGStream(cl, iseed=20260512L)

clusterExport(cl, c(
  "generate_data", "rald", "em_inla_homo", "run_block_bootstrap",
  "worker_fn", "worker_chunk", "scenario_seed",
  "get_true_betas", "pinball_loss",
  "BETA0_TRUE","BETA1_TRUE","BETA2_TRUE","SD_SCH_TRUE","SD_MUN_TRUE",
  "SIGMA_M1","SCALE_M2","SIGMA_BASE3","DELTA_M3","GAMMA0_M4","GAMMA1_M4"
))
clusterEvalQ(cl, {
  suppressPackageStartupMessages(library(INLA))
  inla.setOption(num.threads="1:1")
  inla.setOption(inla.mode="compact")
  NULL
})
cat("Cluster listo.\n\n")

# 7. CHECKPOINT RUNNER
run_with_ckpt <- function(n_mc, ckpt_file, rds_file, chunk_size, make_args) {
  results <- vector("list", n_mc); start_mc <- 1L
  if (file.exists(ckpt_file)) {
    e <- new.env(); load(ckpt_file, envir=e)
    if (!is.null(e$results)) {
      results  <- e$results
      done     <- which(!sapply(results, is.null))
      start_mc <- if (length(done)==0) 1L else max(done)+1L
      cat(sprintf("    Resumiendo desde MC=%d (%d hechos)\n", start_mc, length(done)))
    }
  }
  if (start_mc > n_mc) { cat("    Ya completo.\n"); return(results) }
  
  t0 <- proc.time()
  for (chunk_start in seq(start_mc, n_mc, by=chunk_size)) {
    chunk_end <- min(chunk_start+chunk_size-1L, n_mc)
    idx       <- chunk_start:chunk_end
    cat(sprintf("    [%s] Chunk MC %d..%d  ",
                format(Sys.time(),"%H:%M:%S"), chunk_start, chunk_end))
    flush.console()
    t_ch      <- proc.time()
    args_list <- lapply(idx, make_args)
    chunk_res <- parLapply(cl, args_list, worker_chunk)
    for (i in seq_along(idx)) results[[idx[i]]] <- chunk_res[[i]]
    # Save in two formats: .RData for a fast checkpoint, .rds for analysis
    save(results, file=ckpt_file)
    saveRDS(results, file=rds_file)
    el   <- as.numeric((proc.time()-t_ch)["elapsed"])
    n_ok <- sum(!sapply(results[seq_len(chunk_end)], is.null))
    cat(sprintf("(%.1f min, %d/%d OK)\n", el/60, n_ok, chunk_end))
  }
  cat(sprintf("    Total escenario: %.1f min\n",
              as.numeric((proc.time()-t0)["elapsed"])/60))
  results
}

# Run
cat("\n", strrep("#",70), "\n", sep="")
cat("  EJECUTANDO SIMULACION\n")
cat(strrep("#",70), "\n", sep="")

t_global <- proc.time()
resultados_totales <- list()

for (esc in ESCENARIOS) {
  cat(sprintf("\n### [%s] ESCENARIO %s ###\n", format(Sys.time(),"%H:%M:%S"), esc))
  esc_f <- esc
  resultados_totales[[esc]] <- run_with_ckpt(
    n_mc       = N_MC,
    ckpt_file  = file.path(CKPT_DIR, sprintf("ckpt_%s.RData", esc)),
    rds_file   = file.path(CKPT_DIR, sprintf("resultados_%s.rds", esc)),
    chunk_size = N_WORKERS,
    make_args  = function(mc) list(mc=mc, scenario=esc_f,
                                   n_obs=N_OBS, j_sch=J_SCH, j_mun=J_MUN,
                                   taus=TAUS, B=B_BOOT, boot_level=BOOT_LEVEL)
  )
}

# Save the full object
saveRDS(resultados_totales,
        file = file.path(CKPT_DIR, "resultados_COMPLETOS.rds"))
# Also an .RData version for compatibility
save(resultados_totales, TAUS, ESCENARIOS,
     N_OBS, J_SCH, J_MUN, N_MC, B_BOOT,
     BETA0_TRUE, BETA1_TRUE, BETA2_TRUE,
     SD_SCH_TRUE, SD_MUN_TRUE,
     SIGMA_M1, SCALE_M2, SIGMA_BASE3, DELTA_M3,
     GAMMA0_M4, GAMMA1_M4,
     file = file.path(CKPT_DIR, "resultados_COMPLETOS.RData"))

t_total_min <- as.numeric((proc.time()-t_global)["elapsed"])/60
cat(sprintf("\n\n[%s] Tiempo total: %.1f min\n",
            format(Sys.time(),"%H:%M:%S"), t_total_min))

# Estimar tamano en disco
cat("\nEstimando tamano en disco de los resultados...\n")
tryCatch({
  sz <- file.size(file.path(CKPT_DIR, "resultados_COMPLETOS.rds"))
  cat(sprintf("  resultados_COMPLETOS.rds: %.1f MB\n", sz/1e6))
}, error=function(e) NULL)

# Output tables
fmt_pct <- function(x) if (is.na(x)) "  n/a " else sprintf("%5.1f%%", 100*x)
fmt_num <- function(x, d=3) if (is.na(x)) "  n/a " else sprintf(sprintf("%%6.%df",d), x)

# Table: accuracy + runtimes
cat("\n\n", strrep("=",120), "\n", sep="")
cat(sprintf("  TABLA A - Calidad y tiempos (N_MC=%d, N=%d, B=%d)\n", N_MC, N_OBS, B_BOOT))
cat(strrep("=",120), "\n", sep="")

for (esc in ESCENARIOS) {
  if (is.null(resultados_totales[[esc]])) next
  cat(sprintf("\n### Escenario %s ###\n", esc))
  cat(sprintf("  %-5s  %4s  %8s  %7s  %+7s  %7s  %+7s  %8s  %9s  %8s\n",
              "tau","n","Pinball","RMSE b1","Bias b1","RMSE b2","Bias b2",
              "t EM(s)","t Boot(s)","t Tot(s)"))
  cat(sprintf("  %s\n", strrep("-",106)))
  
  for (tau in TAUS) {
    tk <- as.character(tau)
    tv <- get_true_betas(esc, tau); tb1 <- tv["beta1"]; tb2 <- tv["beta2"]
    rmse1_sq <- bias1 <- rmse2_sq <- bias2 <- pin <- t_em <- t_boot <- t_tot <- numeric(0)
    n_ok <- 0L
    for (r in resultados_totales[[esc]]) {
      if (is.null(r)) next
      pt <- r$res_taus[[tk]]; if (is.null(pt)) next
      if (all(is.na(pt$beta_hat))) next
      n_ok <- n_ok + 1L
      pin    <- c(pin, pt$pinball)
      t_em   <- c(t_em, pt$time_em)
      t_boot <- c(t_boot, pt$time_boot)
      t_tot  <- c(t_tot, pt$time_total)
      if (!is.na(tb1)) {
        rmse1_sq <- c(rmse1_sq, (pt$beta_hat["beta1"] - tb1)^2)
        bias1    <- c(bias1, pt$beta_hat["beta1"] - tb1)
      }
      if (!is.na(tb2)) {
        rmse2_sq <- c(rmse2_sq, (pt$beta_hat["beta2"] - tb2)^2)
        bias2    <- c(bias2, pt$beta_hat["beta2"] - tb2)
      }
    }
    rms1 <- if (length(rmse1_sq)>0) sqrt(mean(rmse1_sq)) else NA_real_
    bi1  <- if (length(bias1)>0)    mean(bias1)         else NA_real_
    rms2 <- if (length(rmse2_sq)>0) sqrt(mean(rmse2_sq)) else NA_real_
    bi2  <- if (length(bias2)>0)    mean(bias2)         else NA_real_
    cat(sprintf("  %.2f  %4d  %8.3f  %7s  %+7s  %7s  %+7s  %8.2f  %9.1f  %8.1f\n",
                tau, n_ok, mean(pin, na.rm=TRUE),
                fmt_num(rms1), fmt_num(bi1), fmt_num(rms2), fmt_num(bi2),
                mean(t_em, na.rm=TRUE), mean(t_boot, na.rm=TRUE),
                mean(t_tot, na.rm=TRUE)))
  }
}

# TABLA B: Cobertura con SE de Monte Carlo
cat("\n\n", strrep("=",95), "\n", sep="")
cat(sprintf("  TABLA B - Cobertura empirica IC bootstrap 95%% (B=%d) con SE Monte Carlo\n", B_BOOT))
cat(strrep("=",95), "\n", sep="")

for (esc in ESCENARIOS) {
  if (is.null(resultados_totales[[esc]])) next
  cat(sprintf("\n### Escenario %s ###\n", esc))
  cat(sprintf("  %-5s  %4s  %14s  %7s  %14s  %7s\n",
              "tau","n","Cob b1 (+-SE)","Long b1","Cob b2 (+-SE)","Long b2"))
  cat(sprintf("  %s\n", strrep("-",70)))
  
  for (tau in TAUS) {
    tk <- as.character(tau)
    tv <- get_true_betas(esc, tau); tb1 <- tv["beta1"]; tb2 <- tv["beta2"]
    cov1 <- len1 <- cov2 <- len2 <- numeric(0); n_ok <- 0L
    for (r in resultados_totales[[esc]]) {
      if (is.null(r)) next
      pt <- r$res_taus[[tk]]; if (is.null(pt)) next
      if (all(is.na(pt$beta_hat))) next
      n_ok <- n_ok + 1L
      if (!is.na(tb1) && !any(is.na(pt$ic_b1))) {
        cov1 <- c(cov1, pt$ic_b1[1] <= tb1 & tb1 <= pt$ic_b1[2])
        len1 <- c(len1, pt$ic_b1[2] - pt$ic_b1[1])
      }
      if (!is.na(tb2) && !any(is.na(pt$ic_b2))) {
        cov2 <- c(cov2, pt$ic_b2[1] <= tb2 & tb2 <= pt$ic_b2[2])
        len2 <- c(len2, pt$ic_b2[2] - pt$ic_b2[1])
      }
    }
    cob1 <- if (length(cov1)>0) mean(cov1) else NA_real_
    lon1 <- if (length(len1)>0) mean(len1) else NA_real_
    cob2 <- if (length(cov2)>0) mean(cov2) else NA_real_
    lon2 <- if (length(len2)>0) mean(len2) else NA_real_
    se1  <- if (length(cov1)>0) sqrt(cob1*(1-cob1)/length(cov1)) else NA_real_
    se2  <- if (length(cov2)>0) sqrt(cob2*(1-cob2)/length(cov2)) else NA_real_
    
    fmt_cov_se <- function(c, s) {
      if (is.na(c)) return("    n/a       ")
      sprintf("%5.1f%% +- %4.1f%%", 100*c, 100*s)
    }
    cat(sprintf("  %.2f  %4d  %14s  %7s  %14s  %7s\n",
                tau, n_ok,
                fmt_cov_se(cob1, se1), fmt_num(lon1),
                fmt_cov_se(cob2, se2), fmt_num(lon2)))
  }
}

cat(sprintf("\n  %s\n", strrep("=",70)))
cat("\n\n")
cat("Archivos guardados en ckpt_cobertura_final/:\n")
cat("  - ckpt_M*.RData       : checkpoints por escenario (reanudacion)\n")
cat("  - resultados_M*.rds   : resultados por escenario (analysis parcial)\n")
cat("  - resultados_COMPLETOS.rds   : TODO en un solo archivo\n")
cat("  - resultados_COMPLETOS.RData : idem en formato .RData\n")
cat("\n")
cat("Contenido de full_dist por replica:\n")
cat("  matriz B x 3 (beta0, beta1, beta2) para cada MC x tau x escenario\n")
cat("  Permite: histogramas, tests de regularidad, IC a distintos niveles,\n")
cat("  recalcular cobertura con valores verdaderos distintos, etc.\n")
cat("\nDONE.\n")