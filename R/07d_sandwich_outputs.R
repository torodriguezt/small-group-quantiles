# Post-proceso de la comparacion sandwich Saber 11 (requiere 06b):
#  (1) filas LaTeX para tab:sum_to_zero_full y tab:sum_to_zero_effects
#  (2) figuras coefficient-paths y forest con bandas sandwich (a _local/paper/figs)
# IC de un efecto w'beta:  w'beta_hat +- crit * sqrt(w' V w), con V = V_shr
# (el sandwich conjunto H^-1 (M+P) H^-1 de eq:sandwich del articulo).

library(ggplot2)
library(stringr)

SW   <- readRDS("_local/checkpoints/sandwich_saber11_comparacion.rds")
TAUS <- c(0.1, 0.25, 0.5, 0.75, 0.9)
OUTD <- "."   # fragmentos .tex al directorio de trabajo

BASE <- c("(Intercept)", paste0("estrato", 1:5), "internet1", "horas1",
          paste0("educ_madre", 1:5), paste0("educ_padre", 1:5), "naturaleza1")

w_of <- function(v) { w <- setNames(rep(0, length(BASE)), BASE); w[names(v)] <- v; w }
minus_sum <- function(prefix) w_of(setNames(rep(-1, 5), paste0(prefix, 1:5)))
one <- function(col) w_of(setNames(1, col))
neg <- function(col) w_of(setNames(-1, col))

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

# efecto + IC sandwich (shrinkage-aware) para un tau
eff_ci <- function(tk, w) {
  s <- SW[[tk]]
  b <- setNames(as.numeric(s$beta), names(s$beta))[BASE]
  V <- s$V_shr[BASE, BASE]
  est <- sum(w * b); se <- sqrt(drop(t(w) %*% V %*% w))
  c(est = est, lo = est - s$crit*se, hi = est + s$crit*se)
}

df_of <- function(effects) do.call(rbind, lapply(as.character(TAUS), function(tk)
  do.call(rbind, lapply(names(effects), function(lbl) {
    e <- eff_ci(tk, effects[[lbl]])
    data.frame(tau = as.numeric(tk), coefficient = lbl,
               estimate = e["est"], lo = e["lo"], hi = e["hi"])
  }))))

df_full <- df_of(effects_full)
df_sel  <- df_of(effects_selected)

# ---------- (1a) LaTeX: tabla completa (apendice) ----------
cell <- function(r) sprintf("$%.2f\\;[%.2f,\\;%.2f]$", r$estimate, r$lo, r$hi)
row_tex <- function(lbl, cat_lbl) {
  cells <- sapply(as.character(TAUS), function(tk) {
    r <- df_full[df_full$coefficient == lbl & df_full$tau == as.numeric(tk), ]
    cell(r)
  })
  sprintf(" & %s & %s \\\\[2pt]", cat_lbl, paste(cells, collapse = " & "))
}
icpt <- sapply(as.character(TAUS), function(tk) cell(within(
  as.data.frame(t(eff_ci(tk, one("(Intercept)")))), {
    estimate <- est })[, c("estimate","lo","hi")]))
lines <- c(
  sprintf("Intercept & & %s \\\\[2pt]", paste(icpt, collapse = " & ")),
  "\\midrule", "\\multirow{6}{*}{Stratum}",
  row_tex("Stratum: 1","1"), row_tex("Stratum: 2","2"), row_tex("Stratum: 3","3"),
  row_tex("Stratum: 4","4"), row_tex("Stratum: 5","5"), row_tex("Stratum: 6","6"),
  "\\midrule", "\\multirow{2}{*}{Internet access}",
  row_tex("Internet access: No","No "), row_tex("Internet access: Yes","Yes"),
  "\\midrule", "\\multirow{2}{*}{Working hours}",
  row_tex("Working hours: Does not work","Does not work"),
  row_tex("Working hours: Works","Works        "),
  "\\midrule", "\\multirow{6}{*}{Mother's education}",
  row_tex("Mother's education: None","None        "),
  row_tex("Mother's education: Primary","Primary     "),
  row_tex("Mother's education: Secondary","Secondary   "),
  row_tex("Mother's education: Technical","Technical   "),
  row_tex("Mother's education: Professional","Professional"),
  row_tex("Mother's education: Postgraduate","Postgraduate"),
  "\\midrule", "\\multirow{6}{*}{Father's education}",
  row_tex("Father's education: None","None        "),
  row_tex("Father's education: Primary","Primary     "),
  row_tex("Father's education: Secondary","Secondary   "),
  row_tex("Father's education: Technical","Technical   "),
  row_tex("Father's education: Professional","Professional"),
  row_tex("Father's education: Postgraduate","Postgraduate"),
  "\\midrule", "\\multirow{2}{*}{School type}",
  row_tex("School type: Private","Private"), row_tex("School type: Public","Public "))
writeLines(lines, file.path(OUTD, "tabla_full_sandwich.tex"))
cat(">>> tabla_full_sandwich.tex\n")

# ---------- (1b) LaTeX: tabla seleccionada (texto principal) ----------
sel_cell <- function(lbl, tau) {
  r <- df_sel[df_sel$coefficient == lbl & abs(df_sel$tau - tau) < 1e-9, ]
  sprintf("$%.1f\\;[%.1f,\\,%.1f]$", r$estimate, r$lo, r$hi)
}
sel_row <- function(lbl) {
  d <- df_sel[df_sel$coefficient == lbl & abs(df_sel$tau - 0.9) < 1e-9, "estimate"] -
       df_sel[df_sel$coefficient == lbl & abs(df_sel$tau - 0.1) < 1e-9, "estimate"]
  sprintf("%s & %s & %s & %s & $%+.1f$ \\\\", lbl,
          sel_cell(lbl, 0.1), sel_cell(lbl, 0.5), sel_cell(lbl, 0.9), d)
}
ic_row <- sapply(c(0.1, 0.5, 0.9), function(tt) {
  e <- eff_ci(as.character(tt), one("(Intercept)"))
  sprintf("$%.1f\\;[%.1f,\\,%.1f]$", e["est"], e["lo"], e["hi"])
})
sel_lines <- c(sprintf("Intercept & %s & %s & %s & \\\\", ic_row[1], ic_row[2], ic_row[3]),
               sapply(names(effects_selected), sel_row))
writeLines(sel_lines, file.path(OUTD, "tabla_sel_sandwich.tex"))
cat(">>> tabla_sel_sandwich.tex\n")

# ---------- (2) Figuras ----------
df_full$coefficient <- factor(df_full$coefficient, levels = names(effects_full))
df_sel$coefficient  <- factor(df_sel$coefficient,  levels = names(effects_selected))

# unified paper template: sequential blues, black panel frame, no grid,
# grey dashed reference elements (shared with 05c_scaling_figures.R)
COL_DARK  <- "#08306B"   # line/points (darkest of the tau ramp)
COL_LIGHT <- "#9ECAE1"   # CI band    (lightest of the tau ramp)

make_paths <- function(df, ncol_facets) {
  ggplot(df, aes(x = tau, y = estimate)) +
    geom_hline(yintercept = 0, linetype = "22", color = "grey55", linewidth = 0.4) +
    geom_ribbon(aes(ymin = lo, ymax = hi), fill = COL_LIGHT, alpha = 0.55) +
    geom_line(color = COL_DARK, linewidth = 0.6) +
    geom_point(color = COL_DARK, size = 1.5) +
    facet_wrap(~ coefficient, scales = "free_y", ncol = ncol_facets) +
    scale_x_continuous(breaks = TAUS, labels = sprintf("%.2f", TAUS),
                       expand = expansion(mult = c(0.06, 0.06))) +
    scale_y_continuous(expand = expansion(mult = c(0.12, 0.12))) +
    labs(x = expression("Quantile level"~tau),
         y = "Effect on the Saber 11 global score (points, sum-to-zero)") +
    theme_bw(base_size = 11) +
    theme(strip.background = element_blank(),
          strip.text = element_text(face = "bold", size = 9, hjust = 0),
          panel.grid = element_blank(),
          panel.border = element_rect(color = "black", linewidth = 0.5),
          panel.spacing = unit(0.9, "lines"),
          axis.text = element_text(color = "black", size = 8.5),
          axis.ticks = element_line(color = "black", linewidth = 0.4))
}
FIGD <- "_local/paper/figs"
# physical sizes chosen so fonts stay >= 8 pt at the LaTeX inclusion width
ggsave(file.path(FIGD, "coefficient_paths_selected.pdf"),
       make_paths(df_sel, 3), width = 7.5, height = 5.6)
ggsave(file.path(FIGD, "coefficient_paths_full.pdf"),
       make_paths(df_full, 4), width = 9.5, height = 12)
cat(">>> coefficient_paths_{selected,full}.pdf\n")

mk_quant <- function(df) factor(sprintf("tau == %.2f", df$tau),
                                levels = sprintf("tau == %.2f", TAUS))
df_sel$Quantile <- mk_quant(df_sel)
df_sel$Category <- factor(as.character(df_sel$coefficient),
                          levels = rev(names(effects_selected)))
# sequential blues: light (tau = 0.10) to dark (tau = 0.90), ordered in grayscale too
pal_tau <- c("#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#08306B")

theme_forest <- theme_bw(base_size = 11) +
  theme(panel.grid.minor = element_blank(),
        panel.grid.major.x = element_blank(),
        panel.grid.major.y = element_line(color = "grey90", linewidth = 0.3),
        panel.border = element_rect(color = "black", linewidth = 0.5),
        axis.text = element_text(color = "black"),
        axis.ticks = element_line(color = "black", linewidth = 0.4),
        legend.position = "bottom",
        legend.margin = margin(0, 0, 0, 0))

p_fsel <- ggplot(df_sel, aes(x = estimate, y = Category, color = Quantile, group = Quantile)) +
  geom_vline(xintercept = 0, linetype = "22", color = "grey55", linewidth = 0.4) +
  geom_errorbarh(aes(xmin = lo, xmax = hi),
                 position = position_dodge(width = 0.7), height = 0, linewidth = 0.6) +
  geom_point(position = position_dodge(width = 0.7), size = 1.9) +
  scale_color_manual(values = pal_tau, labels = sprintf("%.2f", TAUS)) +
  labs(x = "Effect on the Saber 11 global score (points, sum-to-zero)",
       y = NULL, color = expression("Quantile level"~tau)) +
  theme_forest +
  theme(axis.text.y = element_text(size = 10))
ggsave(file.path(FIGD, "forest_plot_selected.pdf"), p_fsel, width = 9, height = 6)

df_full$Quantile <- mk_quant(df_full)
sp <- str_split_fixed(as.character(df_full$coefficient), ": ", 2)
df_full$Variable <- factor(sp[, 1],
  levels = c("Stratum","Internet access","Working hours",
             "Mother's education","Father's education","School type"))
df_full$Category <- factor(sp[, 2], levels = rev(unique(sp[, 2])))
p_ffull <- ggplot(df_full, aes(x = estimate, y = Category, color = Quantile, group = Quantile)) +
  geom_vline(xintercept = 0, linetype = "22", color = "grey55", linewidth = 0.4) +
  geom_errorbarh(aes(xmin = lo, xmax = hi),
                 position = position_dodge(width = 0.7), height = 0, linewidth = 0.55) +
  geom_point(position = position_dodge(width = 0.7), size = 1.7) +
  facet_wrap(~ Variable, scales = "free_y", ncol = 2) +
  scale_color_manual(values = pal_tau, labels = sprintf("%.2f", TAUS)) +
  labs(x = "Effect on the Saber 11 global score (points, sum-to-zero)",
       y = NULL, color = expression("Quantile level"~tau)) +
  theme_forest +
  theme(strip.background = element_blank(),
        strip.text = element_text(face = "bold", size = 10, hjust = 0),
        panel.spacing = unit(1.1, "lines"))
ggsave(file.path(FIGD, "forest_plot_full.pdf"), p_ffull, width = 9, height = 8.5)
cat(">>> forest_plot_{selected,full}.pdf\n")

# resumen de acuerdo sandwich vs bootstrap (para el chat, no para el paper)
cat("\nSanity: intervalo Private school tau=0.9:\n")
print(df_full[df_full$coefficient=="School type: Private" & df_full$tau==0.9, ])
cat("Done.\n")
