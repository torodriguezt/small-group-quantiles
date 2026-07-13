# Single-level validation: EM-INLA vs the established ALD mixed-model packages
# qrLMM and lqmm (which take only one grouping factor), over M1-M4 and five
# quantiles. Pinball loss (on the fixed-effect predictor x^T beta) is comparable
# everywhere; slope RMSE is only reported where the true slope is constant
# (M1/M2 at all tau, M3/M4 at tau=0.5). Long run (qrLMM ~200 s/fit); the CSV is
# written row by row and the script skips cells already present, so it resumes.

source(if (file.exists("sim_lib.R")) "sim_lib.R" else "R/sim_lib.R")

N <- 600L; J1 <- 25L; R <- 50L
SCEN <- c("M1","M2","M3","M4")
TAUS <- c(0.10, 0.25, 0.50, 0.75, 0.90)
BASE_SEED <- 11000L
OUT <- "qrlmm_validacion_M1M4.csv"

# Single-level EM-INLA (g1 only)
fit_eminla_1lev <- function(d, tau, max_iter=40L, tol=1e-4) {
  t0 <- proc.time()[["elapsed"]]
  theta <- (1-2*tau)/(tau*(1-tau)); kappa2 <- 2/(tau*(1-tau))
  fit0 <- inla(y ~ 1 + x1 + x2 + f(g1, model="iid", constr=TRUE),
               data=d, family="gaussian",
               control.predictor=list(compute=TRUE), num.threads=THREADS)
  gamma <- log(max(sqrt(1/fit0$summary.hyperpar[1,"mean"]),1e-10))
  mu_est <- fit0$summary.fitted.values$mean; prec1 <- 1/(15^2)
  fit <- NULL; it <- 0L
  for (i in seq_len(max_iter)) { it <- i
  sig <- exp(gamma); res <- d$y - mu_est
  chi <- pmax(res^2/(kappa2*sig),1e-10); psi <- (theta^2/kappa2+2)/sig
  a <- pmax(sqrt(psi/chi),1e-6); b <- sqrt(chi/psi)+1/psi
  d$ytil <- d$y - theta/a; d$sc <- a/(kappa2*sig)
  fml <- eval(bquote(ytil ~ 1 + x1 + x2 +
                       f(g1, model="iid", hyper=list(prec=list(initial=.(log(prec1)),fixed=TRUE)),constr=TRUE)))
  fit <- inla(fml, data=d, family="gaussian", scale=d$sc,
              control.family=list(hyper=list(prec=list(initial=0,fixed=TRUE))),
              control.predictor=list(compute=TRUE), num.threads=THREADS)
  prec1 <- 1/mean(fit$summary.random$g1$mean^2 + fit$summary.random$g1$sd^2)
  mu_new <- fit$summary.fitted.values$mean; rn <- d$y - mu_new
  A <- pmax((rn^2*a - 2*theta*rn + theta^2*b)/(2*kappa2)+b,1e-10)
  gn <- log(max((2/3)*mean(A),1e-10)); rel <- abs(gn-gamma)/max(abs(gamma),1e-10)
  gamma <- gn; mu_est <- mu_new; if (rel<tol && i>2) break
  }
  fx <- fit$summary.fixed
  list(b0=fx["(Intercept)","mean"], b1=fx["x1","mean"], b2=fx["x2","mean"],
       sd1=sqrt(1/prec1), time=proc.time()[["elapsed"]]-t0)
}

# Pinball (check loss) on the fixed-effect predictor x^T beta
pinball_fixed <- function(f, d, tau) {
  if (is.null(f) || is.null(f$b0)) return(NA_real_)
  check_loss(d$y - (f$b0 + f$b1*d$x1 + f$b2*d$x2), tau)
}

append_row <- function(row) write.table(row, OUT, sep=",", row.names=FALSE,
                                        col.names=!file.exists(OUT), append=file.exists(OUT))

# Cells already completed (to resume without duplicating)
done <- character(0)
if (file.exists(OUT)) {
  old  <- read.csv(OUT)
  done <- unique(paste(old$scenario, old$tau, old$rep, sep="|"))
  cat(sprintf(">>> %d celdas (escenario|tau|rep) ya presentes; se omiten.\n", length(done)))
}

for (sc in SCEN) for (r in seq_len(R)) {
  d <- simulate_data_1lev(N, J1, scenario=sc, seed=BASE_SEED+r)
  for (tau in TAUS) {
    if (paste(sc, tau, r, sep="|") %in% done) next
    fe <- tryCatch(fit_eminla_1lev(d, tau), error=function(e) NULL)
    fq <- tryCatch(fit_qrlmm_1lev(d, tau), error=function(e) NULL)
    fl <- NULL
    if (requireNamespace("lqmm", quietly=TRUE)) {
      fl <- tryCatch({
        t0 <- proc.time()[["elapsed"]]
        m <- lqmm::lqmm(fixed = y ~ x1 + x2, random = ~1, group = g1,
                        tau = tau, data = d)
        co <- as.numeric(coef(m))
        list(b0=co[1], b1=co[2], b2=co[3], time=proc.time()[["elapsed"]]-t0)
      }, error=function(e) NULL)
    }
    for (nm in c("EM-INLA","qrLMM","lqmm")) {
      f <- switch(nm, "EM-INLA"=fe, "qrLMM"=fq, "lqmm"=fl)
      if (is.null(f)) next
      append_row(data.frame(scenario=sc, tau=tau, method=nm, rep=r,
                            b1=f$b1, b2=f$b2,
                            pinball=pinball_fixed(f, d, tau),
                            time=f$time))
    }
    cat(sprintf("%s tau=%.2f rep %d/%d\n", sc, tau, r, R))
  }
}

# Summary: pinball (always), slope RMSE (only where evaluable), runtime
v <- read.csv(OUT)
res <- do.call(rbind, by(v, list(v$scenario, v$tau, v$method), function(s) {
  ev <- true_slopes(as.character(s$scenario[1]), s$tau[1])$evaluable
  data.frame(
    scenario = s$scenario[1], tau = s$tau[1], method = s$method[1],
    Pinball  = round(mean(s$pinball, na.rm=TRUE), 4),
    RMSE_b1  = if (ev) round(sqrt(mean((s$b1-TRUE_B1)^2, na.rm=TRUE)),3) else NA_real_,
    RMSE_b2  = if (ev) round(sqrt(mean((s$b2-TRUE_B2)^2, na.rm=TRUE)),3) else NA_real_,
    t_s      = round(mean(s$time, na.rm=TRUE),1))
}))
ord_m <- c("EM-INLA","lqmm","qrLMM")
res <- res[order(res$scenario, res$tau, match(res$method, ord_m)),]
write.csv(res, "tabla_qrlmm_validacion_M1M4_resumen.csv", row.names=FALSE)
print(res)
