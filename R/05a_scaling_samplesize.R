# Computational scaling of EM-INLA with sample size n under the four error
# scenarios (M1-M4), with the hierarchy growing at the application's ratios
# (~30 students/school, ~12 schools/city) up to n = 400,000. Each scenario is
# swept separately since the EM iteration count (and hence runtime) depends on
# the error type; the goal is to confirm near-linear scaling across all four.
# Reuses the validated DGP and constants from sim_lib.R.
# Outputs: incremental CSV (resumable checkpoint) + PDF figures + log-log fit.

source(if (file.exists("sim_lib.R")) "sim_lib.R" else "R/sim_lib.R")
suppressPackageStartupMessages(library(ggplot2))

# ConfigurationSCENARIOS  <- c("M1","M2","M3","M4")
TAUS       <- c(0.10, 0.25, 0.50, 0.75, 0.90)   # the five quantiles of the study
MAX_ITER   <- 40L
TOL        <- 1e-4
FINAL_FIT  <- FALSE              # FALSE = point-estimation cost (the
# relevant one for the bootstrap); TRUE adds the
# final marginals call
BASE_SEED  <- 20260601L

RUN_MAIN   <- FALSE               # scaling in n under M1-M4
RUN_HMC    <- FALSE              # HMC anchor (off for now)
RUN_LATENT <- TRUE              # latent dimension with n fixed (one scenario)
MAKE_PLOTS <- TRUE

QUICK_TEST <- FALSE              # TRUE => shrink n and R to test the pipeline

OUT_DIR <- "scaling_out"; dir.create(OUT_DIR, showWarnings = FALSE)
CSV_MAIN   <- file.path(OUT_DIR, "scaling_main.csv")
CSV_HMC    <- file.path(OUT_DIR, "scaling_hmc.csv")
CSV_LATENT <- file.path(OUT_DIR, "scaling_latent.csv")

# DISENOS
# (A) Main: J1 = n/30, J2 = J1/12. R decreases with n (large fits are costly).
design_main <- data.frame(
  n = c(2000, 5000, 10000, 25000, 50000, 100000, 200000, 400000),
  R = c(  10,   10,     8,     6,     4,      3,      2,      2)
)
design_main$J1 <- pmax(round(design_main$n / 30), 2L)
design_main$J2 <- pmax(round(design_main$J1 / 12), 2L)

# (B) HMC: only n=2000 (anchors the start; the steep slope is given by the
#     contrast vs the EM-INLA curves up to 400k). R per model
#     because M2 (heavy tail) is ~10x costlier than the rest.
design_hmc <- data.frame(n = 2000, R = 2)
design_hmc$J1 <- pmax(round(design_hmc$n / 30), 2L)
design_hmc$J2 <- pmax(round(design_hmc$J1 / 12), 2L)
R_HMC_BY_SCEN <- list(M1 = 2L, M2 = 1L, M3 = 2L, M4 = 2L)   # M2 is cheaper
HMC_ITER <- 1000L; HMC_WARMUP <- 500L                       # ~0.5x the cost

# (C) Latent dimension (n fixed): all quantiles, comparable to (A)
# n fixed (= LATENT_N); J1 (and J2 = round(J1/12)) vary to isolate
# the effect of the latent-field dimension. For each (scenario, J1, rep)
# one dataset is simulated and all five quantiles are fit on it.
LATENT_N     <- 50000L             # fixed n
LATENT_SCENS <- c("M2","M3","M4")  # M1 ya está hecho

# J1 grows with J2 = floor(J1/12); R decreases to bound the total cost
design_latent <- data.frame(
  J1 = c(   50,  100,  250,  500, 1000, 2500, 5000),
  R  = c(    8,    8,    6,    6,    4,    4,    3)
)
design_latent$J2 <- pmax(2L, as.integer(round(design_latent$J1 / 12)))

if (RUN_LATENT) {
  cat("\n========== (C) DIMENSION LATENTE (n fijo) — todos los tau ==========\n")
  for (sc in LATENT_SCENS) {
    cat(sprintf("\n----- escenario %s -----\n", sc))
    for (i in seq_len(nrow(design_latent))) {
      J1 <- design_latent$J1[i]; J2 <- design_latent$J2[i]; R <- design_latent$R[i]
      for (r in seq_len(R)) {
        
        # any quantiles missing for this (scenario, J1, rep)?
        taus_pending <- TAUS[!sapply(TAUS, function(tt)
          done(CSV_LATENT, c("scenario","J1","tau","rep"), c(sc, J1, tt, r)))]
        if (length(taus_pending) == 0) next
        
        # same data for all tau of this (scenario, J1, rep)
        d <- simulate_data(LATENT_N, J1, J2, scenario = sc,
                           seed = BASE_SEED + J1 + r)
        
        for (tau in taus_pending) {
          gc(reset = TRUE)
          out <- tryCatch(em_inla_timed(d, tau), error = function(e) NULL)
          if (is.null(out)) next
          append_row(data.frame(
            scenario = sc, n = LATENT_N, J1 = J1, J2 = J2,
            tau = tau, rep = r, iters = out$iters,
            t_init = out$t_init, t_em = out$t_em, t_total = out$t_total,
            mem_mb = peak_mem_mb(),
            stamp = format(Sys.time(), "%Y-%m-%d %H:%M:%S")), CSV_LATENT)
          cat(sprintf("  [%s] J1=%d J2=%d tau=%.2f rep %d/%d: total=%.1fs iters=%d\n",
                      sc, J1, J2, tau, r, R, out$t_total, out$iters))
        }
      }
    }
  }
}

if (QUICK_TEST) {
  design_main   <- subset(design_main, n <= 10000); design_main$R <- 2L
  design_hmc    <- subset(design_hmc,  n <= 5000);  design_hmc$R  <- 2L
  design_latent <- subset(design_latent, J1 <= 1000); design_latent$R <- 2L
  SCENARIOS <- c("M1","M2")
}

# Timed EM-INLA (init / EM loop / final fit), effects g1, g2
# Espeja exactamente las ecuaciones de fit_eminla() en sim_lib.R, añadiendo
# the timing breakdown.
.tic <- function() proc.time()[["elapsed"]]

em_inla_timed <- function(d, tau, final_fit = FINAL_FIT,
                          max_iter = MAX_ITER, tol = TOL) {
  theta <- (1 - 2*tau)/(tau*(1-tau)); kappa2 <- 2/(tau*(1-tau))
  
  # (i) Gaussian warm start
  t0 <- .tic()
  fit0 <- inla(y ~ 1 + x1 + x2 +
                 f(g1, model="iid", constr=TRUE) +
                 f(g2, model="iid", constr=TRUE),
               data = d, family = "gaussian",
               control.compute = list(config = FALSE),
               control.predictor = list(compute = TRUE),
               num.threads = THREADS)
  gamma  <- log(max(sqrt(1/fit0$summary.hyperpar[1,"mean"]), 1e-10))
  mu_est <- fit0$summary.fitted.values$mean
  prec1 <- 1/(15^2); prec2 <- 1/(15^2)
  t_init <- .tic() - t0
  
  # (ii) EM loop
  t0 <- .tic(); fit <- NULL; iters <- 0L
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
                         control.compute=list(config=FALSE),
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
  t_em <- .tic() - t0
  if (is.null(fit)) return(NULL)
  
  # (iii) final marginals fit (optional; config=FALSE to save RAM)
  t_final <- 0
  if (final_fit) {
    t0 <- .tic()
    fml_f <- eval(bquote(ytil ~ 1 + x1 + x2 +
                           f(g1, model="iid", hyper=list(prec=list(initial=.(log(prec1)),fixed=TRUE)), constr=TRUE) +
                           f(g2, model="iid", hyper=list(prec=list(initial=.(log(prec2)),fixed=TRUE)), constr=TRUE)))
    invisible(inla(fml_f, data=d, family="gaussian", scale=d$sc,
                   control.family=list(hyper=list(prec=list(initial=0,fixed=TRUE))),
                   control.compute=list(config=FALSE),
                   control.predictor=list(compute=FALSE), num.threads=THREADS))
    t_final <- .tic() - t0
  }
  
  list(iters = iters, sigma = exp(gamma),
       t_init = t_init, t_em = t_em, t_final = t_final,
       t_total = t_init + t_em + t_final)
}

# UTILIDADES
peak_mem_mb <- function() sum(gc(reset = FALSE)[, "max used"] * c(8,8)/1e6)
append_row <- function(row, csv)
  write.table(row, csv, sep=",", row.names=FALSE,
              col.names=!file.exists(csv), append=file.exists(csv))
done <- function(csv, keys, vals) {
  if (!file.exists(csv)) return(FALSE)
  df <- tryCatch(read.csv(csv), error=function(e) NULL)
  if (is.null(df) || !nrow(df)) return(FALSE)
  sel <- rep(TRUE, nrow(df)); for (k in seq_along(keys)) sel <- sel & df[[keys[k]]]==vals[k]
  any(sel)
}

# (A) ESCALAMIENTO EN n BAJO M1-M4
if (RUN_MAIN) {
  cat("\n========== (A) ESCALAMIENTO EN n bajo M1-M4 ==========\n")
  for (sc in SCENARIOS) for (i in seq_len(nrow(design_main))) {
    n <- design_main$n[i]; J1 <- design_main$J1[i]; J2 <- design_main$J2[i]; R <- design_main$R[i]
    cat(sprintf("\n--- %s  n=%d  J1=%d  J2=%d  R=%d ---\n", sc, n, J1, J2, R))
    for (tau in TAUS) for (r in seq_len(R)) {
      if (done(CSV_MAIN, c("scenario","n","tau","rep"), c(sc, n, tau, r))) { next }
      d <- simulate_data(n, J1, J2, scenario = sc, seed = BASE_SEED + n + r)
      gc(reset = TRUE)
      out <- tryCatch(em_inla_timed(d, tau), error=function(e){cat("  [FAIL]",e$message,"\n");NULL})
      if (is.null(out)) next
      append_row(data.frame(scenario=sc, n=n, J1=J1, J2=J2, tau=tau, rep=r,
                            iters=out$iters, sigma=out$sigma, t_init=out$t_init, t_em=out$t_em,
                            t_final=out$t_final, t_total=out$t_total, mem_mb=peak_mem_mb(),
                            threads=THREADS, stamp=format(Sys.time(),"%Y-%m-%d %H:%M:%S")), CSV_MAIN)
      cat(sprintf("  tau=%.2f rep %d/%d: total=%.1fs (init=%.1f em=%.1f) iters=%d\n",
                  tau, r, R, out$t_total, out$t_init, out$t_em, out$iters))
    }
  }
}

# (B) HMC anchor (optional)
if (RUN_HMC) {
  cat("\n========== (B) ANCLA HMC ==========\n")
  for (sc in SCENARIOS) for (i in seq_len(nrow(design_hmc))) {
    n <- design_hmc$n[i]; J1 <- design_hmc$J1[i]; J2 <- design_hmc$J2[i]
    R <- R_HMC_BY_SCEN[[sc]]
    for (tau in TAUS) for (r in seq_len(R)) {
      if (done(CSV_HMC, c("scenario","n","tau","rep"), c(sc, n, tau, r))) next
      d <- simulate_data(n, J1, J2, scenario=sc, seed=BASE_SEED + n + r)
      out <- tryCatch(fit_hmc(d, tau, seed=BASE_SEED+n+r,
                              iter=HMC_ITER, warmup=HMC_WARMUP),
                      error=function(e){cat("  [FAIL]",e$message,"\n");NULL})
      if (is.null(out)) next
      append_row(data.frame(scenario=sc, n=n, tau=tau, rep=r,
                            t_total=out$time, rhat_max=out$rhat,
                            stamp=format(Sys.time(),"%Y-%m-%d %H:%M:%S")), CSV_HMC)
      cat(sprintf("  %s n=%d tau=%.2f rep %d/%d: HMC=%.1fs rhat=%.3f\n",
                  sc, n, tau, r, R, out$time, out$rhat))
    }
  }
}

# (C) DIMENSION LATENTE (n fijo)
if (RUN_LATENT) {
  cat("\n========== (C) DIMENSION LATENTE (n fijo) ==========\n")
  for (i in seq_len(nrow(design_latent))) {
    n <- design_latent$n[i]; J1 <- design_latent$J1[i]; J2 <- design_latent$J2[i]; R <- design_latent$R[i]
    for (r in seq_len(R)) {
      if (done(CSV_LATENT, c("J1","rep"), c(J1, r))) next
      d <- simulate_data(n, J1, J2, scenario=LATENT_SCEN, seed=BASE_SEED + J1 + r)
      gc(reset = TRUE)
      out <- tryCatch(em_inla_timed(d, 0.5), error=function(e) NULL)
      if (is.null(out)) next
      append_row(data.frame(scenario=LATENT_SCEN, n=n, J1=J1, J2=J2, rep=r,
                            iters=out$iters, t_total=out$t_total, mem_mb=peak_mem_mb(),
                            stamp=format(Sys.time(),"%Y-%m-%d %H:%M:%S")), CSV_LATENT)
      cat(sprintf("  J1=%d rep %d/%d: total=%.1fs iters=%d\n", J1, r, R, out$t_total, out$iters))
    }
  }
}

# ANALISIS Y FIGURAS
if (MAKE_PLOTS && file.exists(CSV_MAIN)) {
  cat("\n========== ANALISIS / FIGURAS ==========\n")
  res <- read.csv(CSV_MAIN)
  
  # scaling exponent per scenario:  t ~ n^b
  cat("Exponente de escalamiento  b_hat  (b~1 => casi lineal):\n")
  for (sc in unique(res$scenario)) {
    s <- res[res$scenario==sc, ]
    fit <- lm(log10(t_total) ~ log10(n), data=s); ci <- confint(fit)[2,]
    cat(sprintf("  %s: b_hat=%.3f  IC95%% [%.3f, %.3f]\n", sc, coef(fit)[2], ci[1], ci[2]))
  }
  
  agg <- do.call(rbind, by(res, list(res$scenario, res$n), function(s) data.frame(
    scenario=s$scenario[1], n=s$n[1],
    t_med=median(s$t_total), t_lo=quantile(s$t_total,.25), t_hi=quantile(s$t_total,.75),
    it_med=median(s$iters))))
  
  # Fig 1: time vs n (log-log), one curve per scenario
  ref <- data.frame(n = sort(unique(agg$n)))
  k <- with(agg[agg$n==min(agg$n),], median(t_med))/min(agg$n)
  ref$t <- k * ref$n
  p1 <- ggplot(agg, aes(n, t_med, color=scenario)) +
    geom_ribbon(aes(ymin=t_lo, ymax=t_hi, fill=scenario), alpha=0.12, color=NA) +
    geom_line(linewidth=1) + geom_point(size=2.4) +
    geom_line(data=ref, aes(n, t), inherit.aes=FALSE, linetype="dashed", color="grey50") +
    scale_x_log10() + scale_y_log10() +
    labs(title="EM-INLA: tiempo de computo vs n, por escenario",
         subtitle="Mediana (banda = IQR). Linea punteada = pendiente 1 (lineal).",
         x="n (log)", y="tiempo total (s, log)", color=NULL, fill=NULL) +
    theme_bw(base_size=13)
  ggsave(file.path(OUT_DIR,"fig_scaling_time.pdf"), p1, width=7.5, height=5)
  
  # Fig 2: EM iterations vs n per scenario (should be ~flat)
  p2 <- ggplot(res, aes(factor(n), iters, fill=scenario)) +
    geom_boxplot(outlier.size=0.6, position=position_dodge(0.8)) +
    labs(title="Iteraciones EM hasta convergencia vs n",
         subtitle="Aproximadamente planas: la tasa del EM no depende de n",
         x="n", y="iteraciones EM", fill=NULL) +
    theme_bw(base_size=13) + theme(axis.text.x=element_text(angle=30, hjust=1))
  ggsave(file.path(OUT_DIR,"fig_em_iters.pdf"), p2, width=8, height=5)
  
  cat(sprintf("Figuras guardadas en %s/\n", OUT_DIR))
}

if (MAKE_PLOTS && RUN_LATENT && file.exists(CSV_LATENT)) {
  lat <- read.csv(CSV_LATENT)
  lagg <- do.call(rbind, by(lat, lat$J1, function(s) data.frame(
    J1=s$J1[1], t_med=median(s$t_total),
    t_lo=quantile(s$t_total,.25), t_hi=quantile(s$t_total,.75))))
  p4 <- ggplot(lagg, aes(J1, t_med)) +
    geom_ribbon(aes(ymin=t_lo, ymax=t_hi), alpha=0.18, fill="#756bb1") +
    geom_line(color="#756bb1", linewidth=1) + geom_point(color="#756bb1", size=2.4) +
    scale_x_log10() + scale_y_log10() +
    labs(title=sprintf("EM-INLA: tiempo vs dimension latente (n fijo=%d)", LATENT_N),
         x="numero de colegios J1 (log)", y="tiempo total (s, log)") +
    theme_bw(base_size=13)
  ggsave(file.path(OUT_DIR,"fig_latent_dim.pdf"), p4, width=7.5, height=5)
}

cat("\n>>> Listo.\n")