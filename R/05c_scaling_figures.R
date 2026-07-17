# Figures and LaTeX table for the scaling study. Reads scaling_out/scaling_main.csv
# (stripping null bytes from any interrupted write) and produces fig_scaling_time.pdf
# (time vs n, log-log, one curve per scenario), fig_em_iters.pdf (EM iterations vs n),
# and scaling_time_table.tex; also prints the log-log exponents per scenario.

suppressPackageStartupMessages(library(ggplot2))

OUT_DIR <- if (file.exists("scaling_out/scaling_main.csv")) "scaling_out" else "_local/results/scaling_out"
CSV     <- file.path(OUT_DIR, "scaling_main.csv")
FIGD    <- if (dir.exists("_local/paper/figs")) "_local/paper/figs" else OUT_DIR

# robust read: strip null bytes and corrupted rows
raw <- readLines(CSV, warn = FALSE)
raw <- gsub(rawToChar(as.raw(0)), "", raw, useBytes = TRUE)   # remove nulls from truncated writes
tmp <- tempfile(fileext = ".csv"); writeLines(raw, tmp)
res <- read.csv(tmp)
res <- res[res$scenario %in% c("M1","M2","M3","M4"), ] # drop the junk row (empty scenario)
res <- res[!is.na(res$t_total) & res$t_total > 0 & !is.na(res$n), ]
res$scenario <- factor(res$scenario, levels = c("M1","M2","M3","M4"))

cat("Replicas por celda (scenario x n):\n"); print(table(res$scenario, res$n))

# Scaling exponents  t ~ n^b  (per scenario)
cat("\nScaling exponent  b_hat  (b ~ 1 => linear; b < 1 => sub-linear):\n")
bhat <- do.call(rbind, lapply(levels(res$scenario), function(sc) {
  s <- res[res$scenario == sc, ]
  fit <- lm(log10(t_total) ~ log10(n), data = s)
  ci <- suppressWarnings(confint(fit)[2, ])
  data.frame(scenario = sc, b_hat = unname(coef(fit)[2]),
             lo = ci[1], hi = ci[2])
}))
print(transform(bhat, b_hat = round(b_hat,3), lo = round(lo,3), hi = round(hi,3)),
      row.names = FALSE)

# FIGURE 1 — computation time vs n (log-log), one curve per scenario
agg <- do.call(rbind, by(res, list(res$scenario, res$n), function(s) data.frame(
  scenario = s$scenario[1], n = s$n[1],
  t_med = median(s$t_total),
  t_lo  = quantile(s$t_total, .25), t_hi = quantile(s$t_total, .75))))
agg$scenario <- factor(agg$scenario, levels = c("M1","M2","M3","M4"))

# reference line of slope 1 (linear), anchored at the smallest n
n0 <- min(agg$n); t0 <- median(agg$t_med[agg$n == n0])
ref <- data.frame(n = sort(unique(agg$n))); ref$t <- (t0 / n0) * ref$n

# unified paper template: sequential blues (same ramp as the forest plots),
# black panel frame, no grid, grey dashed reference elements, legend at bottom
pal_scen   <- c(M1 = "#9ECAE1", M2 = "#6BAED6", M3 = "#2171B5", M4 = "#08306B")
shape_scen <- c(M1 = 16, M2 = 17, M3 = 15, M4 = 18)

# legend labels carry the fitted log-log scaling exponent per scenario
lab_scen <- setNames(sprintf("%s (slope %.2f)", bhat$scenario, bhat$b_hat),
                     bhat$scenario)

theme_paper <- theme_bw(base_size = 11) +
  theme(panel.grid = element_blank(),
        panel.border = element_rect(color = "black", linewidth = 0.5),
        axis.text = element_text(color = "black"),
        axis.ticks = element_line(color = "black", linewidth = 0.4),
        legend.position = "bottom",
        legend.margin = margin(0, 0, 0, 0))

p1 <- ggplot(agg, aes(n, t_med, color = scenario, shape = scenario)) +
  geom_line(data = ref, aes(n, t), inherit.aes = FALSE,
            linetype = "22", color = "grey55", linewidth = 0.45) +
  annotate("text", x = max(ref$n), y = max(ref$t),
           label = "linear reference", hjust = 1.05, vjust = 1.8,
           size = 3, color = "grey45") +
  geom_ribbon(aes(ymin = t_lo, ymax = t_hi, fill = scenario),
              alpha = 0.12, color = NA, show.legend = FALSE) +
  geom_line(linewidth = 0.6) +
  geom_point(size = 2.1) +
  scale_x_log10(breaks = c(2e3, 5e3, 1e4, 2.5e4, 5e4, 1e5, 2e5, 4e5),
                labels = scales::label_comma()) +
  scale_y_log10() +
  annotation_logticks(sides = "l", linewidth = 0.3,
                      short = unit(0.06, "cm"), mid = unit(0.1, "cm"),
                      long = unit(0.15, "cm")) +
  scale_color_manual(values = pal_scen, labels = lab_scen) +
  scale_fill_manual(values = pal_scen) +
  scale_shape_manual(values = shape_scen, labels = lab_scen) +
  labs(x = expression("Sample size"~italic(n)~"(log scale)"),
       y = "Computation time per fit (s, log scale)",
       color = NULL, fill = NULL, shape = NULL) +
  theme_paper
ggsave(file.path(OUT_DIR, "fig_scaling_time.pdf"), p1, width = 6.2, height = 4.3)
if (FIGD != OUT_DIR)
  ggsave(file.path(FIGD, "fig_scaling_time.pdf"), p1, width = 6.2, height = 4.3)

# FIGURE 2 — EM iterations to convergence vs n, by scenario (should be ~flat)
p2 <- ggplot(res, aes(factor(n), iters, fill = scenario)) +
  geom_boxplot(outlier.size = 0.6, position = position_dodge(0.8)) +
  labs(x = "Sample size n", y = "EM iterations", fill = NULL) +
  theme_bw(base_size = 13) +
  theme(axis.text.x = element_text(angle = 30, hjust = 1), legend.position = "top")
ggsave(file.path(OUT_DIR, "fig_em_iters.pdf"), p2, width = 8, height = 5)

# LaTeX TABLE — mean computation time (s) by n, scenario, quantile
# mean by (n, scenario, tau); tau across columns
tab <- aggregate(t_total ~ n + scenario + tau, data = res, FUN = mean)
taus <- sort(unique(tab$tau))
ns   <- sort(unique(tab$n))
scen <- c("M1","M2","M3","M4")

fmt <- function(x) if (length(x) == 0 || is.na(x)) "---" else formatC(x, format="f", digits=1)
cell <- function(n, sc, ta) {
  v <- tab$t_total[tab$n==n & tab$scenario==sc & abs(tab$tau-ta)<1e-9]
  fmt(if (length(v)) v[1] else NA)
}

con <- file(file.path(OUT_DIR, "scaling_time_table.tex"), "w")
wl <- function(...) cat(..., "\n", file = con, sep = "")

wl("\\begin{table}[H]")
wl("\\centering")
wl("\\small")
wl("\\caption{EM-INLA mean computation time (seconds per replication) by sample")
wl("         size, scenario, and quantile level, for the two-level hierarchical")
wl("         model with $J_1=n/30$ first-level and $J_2=J_1/12$ second-level groups.}")
wl("\\label{tab:scaling_time}")
wl("\\setlength{\\tabcolsep}{5pt}")
wl("\\begin{tabular}{rl", paste(rep("r", length(taus)), collapse=""), "}")
wl("\\toprule")
wl("\\textbf{$n$} & \\textbf{Model} & ",
   paste(sprintf("\\textbf{$\\tau=%.2f$}", taus), collapse = " & "), " \\\\")
wl("\\midrule")
for (i in seq_along(ns)) {
  nn <- ns[i]
  nlab <- formatC(nn, format = "d", big.mark = "{,}")
  for (j in seq_along(scen)) {
    sc <- scen[j]
    first <- if (j == 1) sprintf("\\multirow{%d}{*}{%s}", length(scen), nlab) else ""
    cells <- paste(sapply(taus, function(ta) cell(nn, sc, ta)), collapse = " & ")
    wl(first, " & ", sc, " & ", cells, " \\\\")
  }
  if (i < length(ns)) wl("\\midrule")
}
wl("\\bottomrule")
wl("\\end{tabular}")
wl("\\end{table}")
close(con)

cat(sprintf("\nSaved: %s/fig_scaling_time.pdf, fig_em_iters.pdf, scaling_time_table.tex\n", OUT_DIR))
cat("Paste the contents of scaling_time_table.tex into the paper.\n")