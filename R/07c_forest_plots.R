# Forest plots of the credible intervals for the Saber 11 application: a
# selected 9-effect panel and the full 24-category panel. Same effect
# definitions and bootstrap bands as the coefficient-path figures.
library(ggplot2)
library(stringr)

fixed_by_tau <- readRDS("summary_fixed_saber11.rds")
resumen_ic   <- readRDS("resultados_saber11_bootstrap_IC.rds")
TAUS <- c(0.1, 0.25, 0.5, 0.75, 0.9)

BASE <- c("(Intercept)", paste0("estrato", 1:5), "internet1", "horas1",
          paste0("educ_madre", 1:5), paste0("educ_padre", 1:5), "naturaleza1")

w_of <- function(v) { w <- setNames(rep(0, length(BASE)), BASE); w[names(v)] <- v; w }
minus_sum <- function(prefix) w_of(setNames(rep(-1, 5), paste0(prefix, 1:5)))
one <- function(col) w_of(setNames(1, col))
neg <- function(col) w_of(setNames(-1, col))

# Full catalogue (exact names from the large table)
effects_full <- list(
  "Stratum: 1" = one("estrato1"), "Stratum: 2" = one("estrato2"),
  "Stratum: 3" = one("estrato3"), "Stratum: 4" = one("estrato4"),
  "Stratum: 5" = one("estrato5"), "Stratum: 6" = minus_sum("estrato"),
  "Internet access: No"  = one("internet1"), "Internet access: Yes" = neg("internet1"),
  "Working hours: Does not work" = one("horas1"), "Working hours: Works" = neg("horas1"),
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
  "School type: Private" = one("naturaleza1"), "School type: Public" = neg("naturaleza1")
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

build_df <- function(effects) {
  do.call(rbind, lapply(as.character(TAUS), function(tk) {
    sf   <- fixed_by_tau[[tk]]
    est  <- setNames(sf[BASE, "mean"], BASE)
    boot <- resumen_ic[[tk]]$boot_ok[, BASE, drop = FALSE]
    do.call(rbind, lapply(names(effects), function(lbl) {
      w    <- effects[[lbl]]
      draw <- as.vector(boot %*% w)
      ci   <- quantile(draw, c(0.025, 0.975), na.rm = TRUE)
      data.frame(tau = as.numeric(tk), coefficient = lbl,
                 estimate = sum(w * est), lo = ci[1], hi = ci[2],
                 stringsAsFactors = FALSE)
    }))
  }))
}

df_full <- build_df(effects_full)
df_sel  <- build_df(effects_selected)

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
  chk(df_full, "Stratum: 6", 0.1, -9.11, -10.46, -7.70),
  chk(df_full, "Mother's education: Postgraduate", 0.1, 11.29, 8.64, 12.04),
  chk(df_sel,  "Private school", 0.9, 6.84, 5.10, 8.49)
)
cat(">>> Verificacion OK\n\n")

# Quantile como factor ordenado (leyenda tau = 0.10 ... 0.90)
mk_quant <- function(df) factor(sprintf("tau == %.2f", df$tau),
                                levels = sprintf("tau == %.2f", TAUS))

# A) Selected forest: one panel, 9 effects, table order (top->bottom)
df_sel$Quantile <- mk_quant(df_sel)
df_sel$Category <- factor(df_sel$coefficient, levels = rev(names(effects_selected)))

p_sel <- ggplot(df_sel, aes(x = estimate, y = Category,
                            color = Quantile, group = Quantile)) +
  geom_vline(xintercept = 0, linetype = "solid", color = "gray80", linewidth = 0.6) +
  geom_errorbarh(aes(xmin = lo, xmax = hi),
                 position = position_dodge(width = 0.7), height = 0, linewidth = 0.8) +
  geom_point(position = position_dodge(width = 0.7), size = 2.4) +
  scale_color_viridis_d(option = "plasma", end = 0.85, direction = -1,
                        labels = scales::parse_format()) +
  labs(x = "Effect on the Saber 11 global score (sum-to-zero, points)",
       y = NULL, color = "Quantile") +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(),
        panel.grid.major.y = element_line(color = "gray92"),
        legend.position = "bottom",
        axis.text.y = element_text(size = 10))

# B) Full forest: facets per variable (same style as the original forest)
df_full$Quantile <- mk_quant(df_full)
sp <- str_split_fixed(df_full$coefficient, ": ", 2)
df_full$Variable <- factor(sp[, 1],
  levels = c("Stratum", "Internet access", "Working hours",
             "Mother's education", "Father's education", "School type"))
# Category order within each facet by order of appearance in the table
cat_levels <- rev(unique(sp[, 2]))
df_full$Category <- factor(sp[, 2], levels = cat_levels)

p_full <- ggplot(df_full, aes(x = estimate, y = Category,
                              color = Quantile, group = Quantile)) +
  geom_vline(xintercept = 0, linetype = "solid", color = "gray80", linewidth = 0.6) +
  geom_errorbarh(aes(xmin = lo, xmax = hi),
                 position = position_dodge(width = 0.7), height = 0, linewidth = 0.7) +
  geom_point(position = position_dodge(width = 0.7), size = 2) +
  facet_wrap(~ Variable, scales = "free_y", ncol = 2) +
  scale_color_viridis_d(option = "plasma", end = 0.85, direction = -1,
                        labels = scales::parse_format()) +
  labs(x = "Effect on the Saber 11 global score (sum-to-zero, points)",
       y = NULL, color = "Quantile") +
  theme_minimal(base_size = 12) +
  theme(strip.text = element_text(face = "bold", size = 11, hjust = 0),
        strip.background = element_rect(fill = "gray95", color = NA),
        panel.grid.minor = element_blank(),
        panel.grid.major.y = element_line(color = "gray92"),
        panel.spacing = unit(1.3, "lines"),
        legend.position = "bottom")

dir.create("plots_quantiles", showWarnings = FALSE)
ggsave("plots_quantiles/forest_plot_selected.pdf", p_sel,  width = 9,  height = 6)
ggsave("plots_quantiles/forest_plot_full.pdf",     p_full, width = 12, height = 10)
ggsave("plots_quantiles/forest_plot_selected.png", p_sel,  width = 9,  height = 6,  dpi = 110)
ggsave("plots_quantiles/forest_plot_full.png",     p_full, width = 12, height = 10, dpi = 95)
cat(">>> forest_plot_selected.pdf / forest_plot_full.pdf\n>>> Done.\n")
