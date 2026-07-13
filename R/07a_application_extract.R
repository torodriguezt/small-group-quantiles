# Extract the compact summary.fixed from the five application checkpoints into a
# small rds, so the figure scripts do not have to reload the full fitted objects.
taus  <- c(0.1, 0.25, 0.5, 0.75, 0.9)
files <- file.path("ckpt_saber11",
                   sprintf("tau_%s.RData", gsub("\\.", "", as.character(taus))))

fixed_by_tau <- list()
for (i in seq_along(taus)) {
  cat(sprintf("[%s] Cargando %s ...\n", format(Sys.time(), "%H:%M:%S"), files[i]))
  e <- new.env()
  load(files[i], envir = e)
  sf <- e$res$fit$summary.fixed
  fixed_by_tau[[as.character(taus[i])]] <- sf
  cat(sprintf("  tau=%.2f  Intercept=%.2f  estrato1=%.2f\n",
              taus[i], sf["(Intercept)", "mean"], sf["estrato1", "mean"]))
  rm(e); gc(verbose = FALSE)
}

saveRDS(fixed_by_tau, "summary_fixed_saber11.rds")
cat("\n>>> Guardado: summary_fixed_saber11.rds\n")

# Check against the paper table (tau=0.10: Intercept 201.83, estrato1 8.39)
sf01 <- fixed_by_tau[["0.1"]]
stopifnot(abs(sf01["(Intercept)", "mean"] - 201.83) < 0.05,
          abs(sf01["estrato1", "mean"] - 8.39) < 0.05)
cat(">>> Verificacion OK: coincide con tab:sum_to_zero_effects\n")
