# Scaling in the latent dimension: n is fixed while J1 (and J2 = round(J1/12))
# grows, isolating the effect of the number of random effects. For each
# (J1, rep) one dataset is simulated and all five quantiles are fit on it.

LATENT_N    <- 50000L          # fixed n
LATENT_SCEN <- "M1"            # reference scenario

# J1 grows with J2 = floor(J1/12); R decreases to bound the total cost
design_latent <- data.frame(
  J1 = c(   50,  100,  250,  500, 1000, 2500, 5000),
  R  = c(    8,    8,    6,    6,    4,    4,    3)
)
design_latent$J2 <- pmax(2L, as.integer(round(design_latent$J1 / 12)))

if (RUN_LATENT) {
  cat("\n========== (C) DIMENSION LATENTE (n fijo) — todos los tau ==========\n")
  for (i in seq_len(nrow(design_latent))) {
    J1 <- design_latent$J1[i]; J2 <- design_latent$J2[i]; R <- design_latent$R[i]
    for (r in seq_len(R)) {
      
      # ¿faltan cuantiles para este (J1, rep)?
      taus_pending <- TAUS[!sapply(TAUS, function(tt)
        done(CSV_LATENT, c("J1","tau","rep"), c(J1, tt, r)))]
      if (length(taus_pending) == 0) next
      
      # same data for all tau of this (J1, rep)
      d <- simulate_data(LATENT_N, J1, J2, scenario = LATENT_SCEN,
                         seed = BASE_SEED + J1 + r)
      
      for (tau in taus_pending) {
        gc(reset = TRUE)
        out <- tryCatch(em_inla_timed(d, tau), error = function(e) NULL)
        if (is.null(out)) next
        append_row(data.frame(
          scenario = LATENT_SCEN, n = LATENT_N, J1 = J1, J2 = J2,
          tau = tau, rep = r, iters = out$iters,
          t_init = out$t_init, t_em = out$t_em, t_total = out$t_total,
          mem_mb = peak_mem_mb(),
          stamp = format(Sys.time(), "%Y-%m-%d %H:%M:%S")), CSV_LATENT)
        cat(sprintf("  J1=%d J2=%d tau=%.2f rep %d/%d: total=%.1fs iters=%d\n",
                    J1, J2, tau, r, R, out$t_total, out$iters))
      }
    }
  }
}