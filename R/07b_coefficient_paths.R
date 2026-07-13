# Coefficient-path figures for the Saber 11 application: a selected 9-effect
# panel and the full 24-category panel. Point estimates come from EM-INLA;
# bands are 2.5/97.5 percentiles of the 200 cluster-bootstrap replicates, with
# the sum-to-zero reference levels reconstructed per replicate as -sum(free).
library(ggplot2)

fixed_by_tau <- readRDS("summary_fixed_saber11.rds")
resumen_ic   <- readRDS("resultados_saber11_bootstrap_IC.rds")
TAUS <- c(0.1, 0.25, 0.5, 0.75, 0.9)

BASE <- c("(Intercept)", paste0("estrato", 1:5), "internet1", "horas1",
          paste0("educ_madre", 1:5), paste0("educ_padre", 1:5), "naturaleza1")

# Each effect as a linear combination of the 19 columns
w_of <- function(...) {
  v <- c(...)
  w <- setNames(rep(0, length(BASE)), BASE)
  w[names(v)] <- v
  w
}
minus_sum <- function(prefix) {
  v <- setNames(rep(-1, 5), paste0(prefix, 1:5))
  w_of(v)
}
one <- function(col) w_of(setNames(1, col))
neg <- function(col) w_of(setNames(-1, col))

# Full catalogue (exact names from the large table)
effects_full <- list(
  "Stratum: 1" = one("estrato1"),
  "Stratum: 2" = one("estrato2"),
  "Stratum: 3" = one("estrato3"),
  "Stratum: 4" = one("estrato4"),
  "Stratum: 5" = one("estrato5"),
  "Stratum: 6" = minus_sum("estrato"),
  "Internet access: No"  = one("internet1"),
  "Internet access: Yes" = neg("internet1"),
  "Working hours: Does not work" = one("horas1"),
  "Working hours: Works"         = neg("horas1"),
  "Mother's education: None"         = one("educ_madre1"),
  "Mother's education: Primary"      = one("educ_madre2"),
  "Mother's education: Secondary"    = one("educ_madre3"),
  "Mother's education: Technical"    = one("educ_madre4"),
  "Mother's education: Professional" = one("educ_madre5"),
  "Mother's education: Postgraduate" = minus_sum("educ_madre"),
  "Father's education: None"         = one("educ_padre1"),
  "Father's education: Primary"      = one("educ_padre2"),
  "Father's education: Secondary"    = one("educ_padre3"),
  "Father's education: Technical"    = one("educ_padre4"),
  "Father's education: Professional" = one("educ_padre5"),
  "Father's education: Postgraduate" = minus_sum("educ_padre"),
  "School type: Private" = one("naturaleza1"),
  "School type: Public"  = neg("naturaleza1")
)

# Compact selection (exact names from the short table)
effects_selected <- list(
  "Stratum 1 (lowest)"   = one("estrato1"),
  "Stratum 6 (highest)"  = minus_sum("estrato"),
  "Mother: no schooling" = one("educ_madre1"),
  "Mother: postgraduate" = minus_sum("educ_madre"),
  "Father: no schooling" = one("educ_padre1"),
  "Father: postgraduate" = minus_sum("educ_padre"),
  "Home internet access" = neg("internet1"),
  "Works while studying" = neg("horas1"),
  "Private school"       = one("naturaleza1")
)

# Build the tau x effect data frame
build_df <- function(effects) {
  do.call(rbind, lapply(as.character(TAUS), function(tk) {
    sf   <- fixed_by_tau[[tk]]
    est  <- setNames(sf[BASE, "mean"], BASE)
    boot <- resumen_ic[[tk]]$boot_ok[, BASE, drop = FALSE]
    do.call(rbind, lapply(names(effects), function(lbl) {
      w    <- effects[[lbl]]
      draw <- as.vector(boot %*% w)             # 200 bootstrap replicates of the effect
      ci   <- quantile(draw, c(0.025, 0.975), na.rm = TRUE)
      data.frame(tau = as.numeric(tk), coefficient = lbl,
                 estimate = sum(w * est), lo = ci[1], hi = ci[2],
                 stringsAsFactors = FALSE)
    }))
  }))
}

df_full <- build_df(effects_full)
df_sel  <- build_df(effects_selected)
df_full$coefficient <- factor(df_full$coefficient, levels = names(effects_full))
df_sel$coefficient  <- factor(df_sel$coefficient,  levels = names(effects_selected))

# Check against the paper table
chk <- function(df, lbl, tau, est, lo, hi, tol = 0.06) {
  r <- df[df$coefficient == lbl & df$tau == tau, ]
  ok <- abs(r$estimate - est) < tol && abs(r$lo - lo) < tol && abs(r$hi - hi) < tol
  cat(sprintf("  %-35s tau=%.2f  est=%7.2f [%6.2f, %6.2f]  %s\n",
              lbl, tau, r$estimate, r$lo, r$hi, if (ok) "OK" else "** DIFIERE **"))
  ok
}
cat("Verificacion contra tab:sum_to_zero_effects:\n")
stopifnot(
  chk(df_full, "Stratum: 1", 0.1, 8.39, 7.80, 8.87),
  chk(df_full, "Stratum: 6", 0.1, -9.11, -10.46, -7.70),
  chk(df_full, "Mother's education: Postgraduate", 0.1, 11.29, 8.64, 12.04),
  chk(df_full, "Internet access: Yes", 0.1, 1.25, 0.94, 1.47),
  chk(df_full, "Father's education: Postgraduate", 0.9, 14.51, 13.60, 16.37),
  chk(df_sel,  "Works while studying", 0.5, -3.61, -3.65, -3.02),
  chk(df_sel,  "Private school", 0.9, 6.84, 5.10, 8.49)
)
cat(">>> Verificacion OK\n\n")

# Plot builder (same style as the paper)
make_paths <- function(df, ncol_facets) {
  ggplot(df, aes(x = tau, y = estimate)) +
    geom_hline(yintercept = 0, linetype = "dashed",
               color = "indianred", alpha = 0.8) +
    geom_ribbon(aes(ymin = lo, ymax = hi), fill = "steelblue", alpha = 0.3) +
    geom_line(color = "midnightblue", linewidth = 1) +
    geom_point(color = "midnightblue", size = 2) +
    facet_wrap(~ coefficient, scales = "free_y", ncol = ncol_facets) +
    scale_x_continuous(breaks = TAUS, labels = sprintf("%.2f", TAUS),
                       expand = expansion(mult = c(0.08, 0.08))) +
    scale_y_continuous(expand = expansion(mult = c(0.15, 0.15))) +
    labs(x = expression(paste("Quantile (", tau, ")")),
         y = "Estimated effect on the Saber 11 global score (sum-to-zero)") +
    theme_bw(base_size = 12) +
    theme(strip.text = element_text(face = "bold", size = 9),
          panel.grid.minor = element_blank(),
          panel.spacing = unit(1.2, "lines"),
          axis.text.x = element_text(angle = 45, hjust = 1, size = 9),
          axis.text.y = element_text(size = 9))
}

dir.create("plots_quantiles", showWarnings = FALSE)

p_sel <- make_paths(df_sel, ncol_facets = 3)
ggsave("plots_quantiles/coefficient_paths_selected.pdf",
       plot = p_sel, width = 11, height = 8)
cat(">>> plots_quantiles/coefficient_paths_selected.pdf\n")

p_full <- make_paths(df_full, ncol_facets = 4)
ggsave("plots_quantiles/coefficient_paths_full.pdf",
       plot = p_full, width = 15, height = 16)
cat(">>> plots_quantiles/coefficient_paths_full.pdf\n")

# PNGs de inspeccion rapida
ggsave("plots_quantiles/coefficient_paths_selected.png",
       plot = p_sel, width = 11, height = 8, dpi = 110)
ggsave("plots_quantiles/coefficient_paths_full.png",
       plot = p_full, width = 15, height = 16, dpi = 90)
cat(">>> Done.\n")
