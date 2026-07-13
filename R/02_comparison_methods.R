# Point-estimation accuracy and runtime for the two-level design. For each
# (scenario, tau, method) it averages over R replicates: pinball, RMSE/bias of
# the slopes and random-effect SDs, runtime, and the quantile-crossing rate.
# Methods: EM-INLA, EQREM, HMC. Results are checkpointed incrementally to CSV.

source(if (file.exists("sim_lib.R")) "sim_lib.R" else "R/sim_lib.R")

# Configuration
N         <- 600L
J1        <- 25L
J2        <- 8L
R         <- 25L
SCENARIOS <- c("M1","M2","M3","M4")
TAUS      <- c(0.10, 0.25, 0.50, 0.75, 0.90)
RUN_HMC   <- TRUE                      # <- set TRUE to also run HMC
BASE_SEED <- 7000L
OUT <- "tabla_costo_25.csv"

METHODS   <- c("EM-INLA", "EQREM")
if (RUN_HMC) METHODS <- c(METHODS, "HMC")

# Replicates per method: HMC is expensive, so it uses fewer (R=25).
# EM-INLA and EQREM use the full R. For HMC in the tails (0.1/0.9) consider
# lowering it further or filtering TAUS.
R_BY_METHOD <- list("EM-INLA"=R, "EQREM"=R, "HMC"=25L)

fit_dispatch <- function(method, d, tau, seed) {
  switch(method,
         "EM-INLA" = fit_eminla(d, tau, final = FALSE),   # CI no se usa aqui
         "EQREM"   = fit_eqrem(d, tau, bahadur = FALSE),
         "HMC"     = fit_hmc(d, tau, seed = seed))
}

done <- function(sc, tau, method, r) {
  if (!file.exists(OUT)) return(FALSE)
  df <- read.csv(OUT)
  any(df$scenario==sc & abs(df$tau-tau)<1e-8 & df$method==method & df$rep==r)
}
append_row <- function(row) {
  write.table(row, OUT, sep=",", row.names=FALSE,
              col.names=!file.exists(OUT), append=file.exists(OUT))
}

# Main loop: replicate (outer), tau (inner), method (inner)
for (sc in SCENARIOS) {
  for (r in seq_len(R)) {
    seed <- BASE_SEED + r
    d <- simulate_data(N, J1, J2, scenario = sc, seed = seed)
    for (method in METHODS) {
      Rm <- R_BY_METHOD[[method]]; if (r > Rm) next
      # keep beta per tau to compute crossing within the replicate
      betas <- list()
      for (tau in TAUS) {
        if (done(sc, tau, method, r)) next
        ts <- true_slopes(sc, tau)
        fit <- tryCatch(fit_dispatch(method, d, tau, seed),
                        error = function(e) list(ok = FALSE))
        if (isFALSE(fit$ok)) {
          append_row(data.frame(scenario=sc, tau=tau, method=method, rep=r,
                                pinball=NA, b1=NA, b2=NA, sd1=NA, sd2=NA, time=NA, ok=0))
          next
        }
        resid <- d$y - (fit$b0 + fit$b1*d$x1 + fit$b2*d$x2)  # no RE (fixed effects)
        pb <- check_loss(resid, tau)
        betas[[as.character(tau)]] <- c(fit$b0, fit$b1, fit$b2)
        append_row(data.frame(scenario=sc, tau=tau, method=method, rep=r,
                              pinball=pb,
                              b1 = if (ts$evaluable) fit$b1 else NA,
                              b2 = if (ts$evaluable) fit$b2 else NA,
                              sd1 = fit$sd1, sd2 = fit$sd2,
                              time = fit$time, ok = 1))
      }
      # crossing: on an x grid, Q_tau should increase with tau
      if (length(betas) == length(TAUS)) {
        xg <- data.frame(x1 = quantile(d$x1, c(.1,.5,.9)),
                         x2 = quantile(d$x2, c(.1,.5,.9)))
        Q <- sapply(TAUS, function(tt) {
          bb <- betas[[as.character(tt)]]
          bb[1] + bb[2]*xg$x1 + bb[3]*xg$x2
        })
        crossed <- any(apply(Q, 1, function(row) any(diff(row) < 0)))
        write.table(data.frame(scenario=sc, method=method, rep=r,
                               crossed = as.integer(crossed)),
                    "tabla_cruce.csv", sep=",", row.names=FALSE,
                    col.names=!file.exists("tabla_cruce.csv"),
                    append=file.exists("tabla_cruce.csv"))
      }
    }
    cat(sprintf("[%s] %s rep %d/%d listo\n", format(Sys.time(),"%H:%M:%S"), sc, r, R))
  }
}

# RESUMEN -> tabla final
res <- read.csv(OUT)
res <- res[res$ok == 1, ]
agg <- do.call(rbind, by(res, list(res$scenario, res$tau, res$method), function(s) {
  ev <- !all(is.na(s$b1))
  data.frame(
    scenario = s$scenario[1], tau = s$tau[1], method = s$method[1],
    t_s     = round(mean(s$time, na.rm=TRUE), 1),
    pinball = round(mean(s$pinball, na.rm=TRUE), 4),
    RMSE_b1 = if (ev) round(sqrt(mean((s$b1-TRUE_B1)^2, na.rm=TRUE)),3) else NA,
    Bias_b1 = if (ev) round(mean(s$b1-TRUE_B1, na.rm=TRUE),3) else NA,
    RMSE_b2 = if (ev) round(sqrt(mean((s$b2-TRUE_B2)^2, na.rm=TRUE)),3) else NA,
    Bias_b2 = if (ev) round(mean(s$b2-TRUE_B2, na.rm=TRUE),3) else NA,
    RMSE_sd1= round(sqrt(mean((s$sd1-TRUE_SD1)^2, na.rm=TRUE)),3),
    RMSE_sd2= round(sqrt(mean((s$sd2-TRUE_SD2)^2, na.rm=TRUE)),3)
  )
}))
agg <- agg[order(agg$scenario, agg$tau, agg$method), ]
write.csv(agg, "tabla_precision_resumen.csv", row.names = FALSE)

if (file.exists("tabla_cruce.csv")) {
  cz <- read.csv("tabla_cruce.csv")
  cross_rate <- aggregate(crossed ~ scenario + method, cz, mean)
  write.csv(cross_rate, "tabla_cruce_resumen.csv", row.names = FALSE)
  cat("\nTasa de cruce por escenario/metodo:\n"); print(cross_rate)
}
cat("\nResumen en tabla_precision_resumen.csv\n")
print(agg)