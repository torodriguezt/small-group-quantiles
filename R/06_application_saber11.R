# Hierarchical Bayesian quantile regression for the Prueba Saber 11 data
# (Colombia): EM-INLA point estimates plus a city-level cluster bootstrap,
# fit at five quantile levels. Point fits and bootstrap replicates are
# checkpointed per quantile so the (multi-day) run can be resumed.

suppressPackageStartupMessages({
  library(INLA)
  library(ggplot2)
})

# Configuration
B_BOOT      <- 200L
BOOT_LEVEL  <- "city"
CKPT_EVERY  <- 5L
ALPHA       <- 0.05
TAUS        <- c(0.10, 0.25, 0.50, 0.75, 0.90)
# Split across 2 machines: c(0.10,0.25,0.50) on one, c(0.75,0.90) on the other.

N_THREADS <- max(1L, parallel::detectCores() - 1L)
MAX_ITER  <- 40L
TOL       <- 1e-4

dir.create("ckpt_saber11",      showWarnings = FALSE)
dir.create("ckpt_saber11_boot", showWarnings = FALSE)
dir.create("plots_quantiles",   showWarnings = FALSE)

# Load, clean, recode
cat("Leyendo SB11_20232.TXT ...\n")
datos <- as.data.frame(readr::read_delim("SB11_20232.TXT", delim = "\u00ac",
                                         quote = "", show_col_types = FALSE))
cat("Filas leidas:", nrow(datos), "\n")

vars_req <- c("FAMI_TIENEINTERNET","FAMI_ESTRATOVIVIENDA","ESTU_HORASSEMANATRABAJA",
              "FAMI_EDUCACIONMADRE","FAMI_EDUCACIONPADRE","PUNT_GLOBAL",
              "COLE_CODIGO_ICFES","COLE_COD_MCPIO_UBICACION","COLE_NATURALEZA")
for (v in vars_req) datos <- datos[!is.na(datos[[v]]) & datos[[v]] != "", ]
datos <- datos[!datos$FAMI_EDUCACIONMADRE %in% c("No sabe","No Aplica") &
                 !datos$FAMI_EDUCACIONPADRE  %in% c("No sabe","No Aplica"), ]
datos <- datos[datos$FAMI_ESTRATOVIVIENDA != "Sin Estrato", ]
cat("Datos limpios:", nrow(datos), "\n")

datos$internet <- factor(ifelse(datos$FAMI_TIENEINTERNET == "Si", "Si", "No"))
datos$estrato <- factor(ifelse(datos$FAMI_ESTRATOVIVIENDA == "Estrato 1", 1L,
                               ifelse(datos$FAMI_ESTRATOVIVIENDA == "Estrato 2", 2L,
                                      ifelse(datos$FAMI_ESTRATOVIVIENDA == "Estrato 3", 3L,
                                             ifelse(datos$FAMI_ESTRATOVIVIENDA == "Estrato 4", 4L,
                                                    ifelse(datos$FAMI_ESTRATOVIVIENDA == "Estrato 5", 5L, 6L))))))
datos$horas <- factor(ifelse(datos$ESTU_HORASSEMANATRABAJA == "0", "No_trabaja", "Trabaja"))

agrupar_educacion <- function(nivel) {
  nivel <- trimws(nivel)
  if      (nivel == "Ninguno") return("Ninguno")
  else if (nivel %in% c("Primaria completa","Primaria incompleta")) return("Primaria")
  else if (nivel %in% c("Secundaria (Bachillerato) completa",
                        "Secundaria (Bachillerato) incompleta")) return("Secundaria")
  else if (nivel %in% c("T\u00e9cnica o tecnol\u00f3gica completa",
                        "T\u00e9cnica o tecnol\u00f3gica incompleta")) return("Tecnica")
  else if (nivel %in% c("Educaci\u00f3n profesional completa",
                        "Educaci\u00f3n profesional incompleta")) return("Profesional")
  else if (nivel == "Postgrado") return("Postgrado")
  else return(NA_character_)
}
niveles_educ <- c("Ninguno","Primaria","Secundaria","Tecnica","Profesional","Postgrado")
datos$educ_madre <- factor(sapply(datos$FAMI_EDUCACIONMADRE, agrupar_educacion), levels = niveles_educ)
datos$educ_padre <- factor(sapply(datos$FAMI_EDUCACIONPADRE, agrupar_educacion), levels = niveles_educ)
datos$naturaleza <- factor(datos$COLE_NATURALEZA)

datos <- datos[complete.cases(datos[, c("internet","estrato","horas",
                                        "educ_madre","educ_padre","naturaleza","PUNT_GLOBAL")]), ]

munis_unicos <- sort(unique(datos$COLE_COD_MCPIO_UBICACION))
coles_unicos <- sort(unique(datos$COLE_CODIGO_ICFES))
datos$muni_idx <- as.integer(factor(datos$COLE_COD_MCPIO_UBICACION, levels = munis_unicos))
datos$cole_idx <- as.integer(factor(datos$COLE_CODIGO_ICFES,        levels = coles_unicos))
datos$y <- as.numeric(datos$PUNT_GLOBAL)
datos <- datos[, c("y","estrato","internet","horas","educ_madre","educ_padre",
                   "naturaleza","cole_idx","muni_idx")]

N <- nrow(datos); n_coles <- length(coles_unicos); n_munis <- length(munis_unicos)
cat(sprintf("\n  Estudiantes: %d | Colegios: %d | Municipios: %d\n\n", N, n_coles, n_munis))

FACT_VARS <- c("estrato","internet","horas","educ_madre","educ_padre","naturaleza")
for (v in FACT_VARS) contrasts(datos[[v]]) <- contr.sum(levels(datos[[v]]))
FORMULA_RHS <- ~ 1 + estrato + internet + horas + educ_madre + educ_padre + naturaleza

# 4. EM-INLA
em_inla_fit <- function(d, tau, init = NULL, max_iter = MAX_ITER, tol = TOL,
                        n_threads = N_THREADS, final_marginals = FALSE, verbose = FALSE) {
  theta  <- (1 - 2*tau)/(tau*(1-tau)); kappa2 <- 2/(tau*(1-tau))
  
  if (is.null(init)) {
    fit0 <- inla(update(FORMULA_RHS, y ~ . +
                          f(cole_idx, model="iid", constr=TRUE) +
                          f(muni_idx, model="iid", constr=TRUE)),
                 data = d, family = "gaussian", control.compute = list(config = FALSE),
                 num.threads = n_threads, verbose = FALSE)
    gamma     <- log(max(sqrt(1/fit0$summary.hyperpar[1,"mean"]), 1e-10))
    mu_est    <- fit0$summary.fitted.values$mean
    prec_cole <- 1/(15^2); prec_muni <- 1/(15^2)
  } else {
    gamma <- init$gamma; prec_cole <- init$prec_cole; prec_muni <- init$prec_muni
    mu_est <- rep(mean(d$y), nrow(d))
  }
  
  fit_em <- NULL
  for (iter in seq_len(max_iter)) {
    sigma_i <- exp(gamma); res <- d$y - mu_est
    chi_i <- pmax(res^2/(kappa2*sigma_i), 1e-10)
    psi_i <- (theta^2/kappa2 + 2)/sigma_i
    a_i   <- pmax(sqrt(psi_i/chi_i), 1e-6); b_i <- sqrt(chi_i/psi_i) + 1/psi_i
    d$y_tilde <- d$y - theta/a_i; d$scale_vec <- a_i/(kappa2*sigma_i)
    
    fml <- eval(bquote(
      y_tilde ~ 1 + estrato + internet + horas + educ_madre + educ_padre + naturaleza +
        f(cole_idx, model="iid", hyper=list(prec=list(initial=.(log(prec_cole)), fixed=TRUE)), constr=TRUE) +
        f(muni_idx, model="iid", hyper=list(prec=list(initial=.(log(prec_muni)), fixed=TRUE)), constr=TRUE)
    ))
    fit_em <- tryCatch(
      inla(fml, data = d, family = "gaussian", scale = d$scale_vec,
           control.family = list(hyper = list(prec = list(initial = 0, fixed = TRUE))),
           control.compute = list(config = FALSE), control.predictor = list(compute = TRUE),
           num.threads = n_threads, verbose = FALSE),
      error = function(e) { if (verbose) cat("  [!] INLA:", e$message, "\n"); NULL })
    if (is.null(fit_em)) break
    
    prec_cole <- 1/mean(fit_em$summary.random$cole_idx$mean^2 + fit_em$summary.random$cole_idx$sd^2)
    prec_muni <- 1/mean(fit_em$summary.random$muni_idx$mean^2 + fit_em$summary.random$muni_idx$sd^2)
    mu_new <- fit_em$summary.fitted.values$mean; res_new <- d$y - mu_new
    A_i <- pmax((res_new^2*a_i - 2*theta*res_new + theta^2*b_i)/(2*kappa2) + b_i, 1e-10)
    gamma_new <- log(max((2/3)*mean(A_i), 1e-10))
    rel_change <- abs(gamma_new - gamma)/max(abs(gamma), 1e-10)
    gamma <- gamma_new; mu_est <- mu_new
    if (verbose) cat(sprintf("    iter %2d: sigma=%.3f rel=%.6f\n", iter, exp(gamma), rel_change))
    if (rel_change < tol && iter > 2) break
  }
  if (is.null(fit_em)) return(NULL)
  
  fx <- fit_em$summary.fixed
  # beta with names (the column drops rownames unless forced)
  beta_named <- setNames(fx[, "mean"], rownames(fx))
  
  if (final_marginals) {
    fml_final <- eval(bquote(
      y_tilde ~ 1 + estrato + internet + horas + educ_madre + educ_padre + naturaleza +
        f(cole_idx, model="iid", hyper=list(prec=list(initial=.(log(prec_cole)), fixed=TRUE)), constr=TRUE) +
        f(muni_idx, model="iid", hyper=list(prec=list(initial=.(log(prec_muni)), fixed=TRUE)), constr=TRUE)
    ))
    fit_final <- inla(fml_final, data = d, family = "gaussian", scale = d$scale_vec,
                      control.family = list(hyper = list(prec = list(initial = 0, fixed = TRUE))),
                      control.compute = list(config = TRUE, dic = TRUE, waic = TRUE),
                      control.predictor = list(compute = TRUE), num.threads = n_threads, verbose = FALSE)
    fxf <- fit_final$summary.fixed
    return(list(fit = fit_final, tau = tau, sigma = exp(gamma),
                prec_cole = prec_cole, prec_muni = prec_muni,
                sd_cole = sqrt(1/prec_cole), sd_muni = sqrt(1/prec_muni),
                beta = setNames(fxf[, "mean"], rownames(fxf)),
                beta_names = rownames(fxf), n_iter = iter))
  }
  list(beta = beta_named, beta_names = rownames(fx),
       sigma = exp(gamma), prec_cole = prec_cole, prec_muni = prec_muni, n_iter = iter)
}

# 5. AJUSTE PUNTUAL POR CUANTIL
resultados_todos <- list()
for (TAU in TAUS) {
  tau_key <- as.character(TAU)
  ckpt_f  <- file.path("ckpt_saber11", sprintf("tau_%s.RData", gsub("\\.", "", tau_key)))
  if (file.exists(ckpt_f)) {
    e <- new.env(); load(ckpt_f, envir = e); resultados_todos[[tau_key]] <- e$res
    cat(sprintf(">>> tau=%.2f: punto cargado de checkpoint.\n", TAU)); next
  }
  cat(sprintf("\n### PUNTO tau = %.2f ###\n", TAU))
  res <- em_inla_fit(datos, TAU, init = NULL, final_marginals = TRUE, verbose = TRUE)
  resultados_todos[[tau_key]] <- res
  save(res, file = ckpt_f)
}
save(resultados_todos, file = "resultados_saber11.RData")
COEF_NAMES <- rownames(resultados_todos[[as.character(TAUS[1])]]$fit$summary.fixed)

# 6. CLUSTER BOOTSTRAP
clu_col     <- if (BOOT_LEVEL == "city") "muni_idx" else "cole_idx"
rows_by_clu <- split(seq_len(N), datos[[clu_col]])
clu_ids     <- as.integer(names(rows_by_clu)); G_total <- length(clu_ids)
cat(sprintf("\nBootstrap '%s': %d clusters, B=%d, %d cuantiles.\n",
            BOOT_LEVEL, G_total, B_BOOT, length(TAUS)))

build_boot_data <- function() {
  samp <- sample(seq_along(clu_ids), G_total, replace = TRUE)
  pieces <- vector("list", G_total); cole_offset <- 0L
  for (k in seq_along(samp)) {
    rows <- rows_by_clu[[ samp[k] ]]
    dk <- datos[rows, c("y","estrato","internet","horas",
                        "educ_madre","educ_padre","naturaleza","cole_idx"), drop = FALSE]
    dk$cole_idx <- cole_offset + as.integer(factor(dk$cole_idx))
    cole_offset <- cole_offset + length(unique(datos$cole_idx[rows]))
    dk$muni_idx <- k; pieces[[k]] <- dk
  }
  out <- do.call(rbind, pieces)
  out$muni_idx <- as.integer(out$muni_idx); out$cole_idx <- as.integer(out$cole_idx)
  for (v in FACT_VARS) contrasts(out[[v]]) <- contr.sum(levels(out[[v]]))
  out
}

# Pre-check: contrasts + matching names + a simulated save
cat("\n>>> Verificacion previa (fail-fast)...\n")
local({
  set.seed(20260601L)
  bd <- build_boot_data()
  if (is.null(attr(bd$estrato, "contrasts"))) stop("FALLO: contrastes no restaurados.")
  warm0 <- resultados_todos[[as.character(TAUS[1])]]
  init0 <- list(gamma = log(warm0$sigma), prec_cole = warm0$prec_cole, prec_muni = warm0$prec_muni)
  f <- em_inla_fit(bd, TAUS[1], init = init0, final_marginals = FALSE)
  if (is.null(f) || any(is.na(f$beta))) stop("FALLO: refit de prueba sin betas validos.")
  idx_chk <- match(f$beta_names, COEF_NAMES)
  if (all(is.na(idx_chk))) stop("FALLO: los nombres de coeficientes NO casan con COEF_NAMES.")
  test_row <- rep(NA_real_, length(COEF_NAMES))
  test_row[idx_chk[!is.na(idx_chk)]] <- f$beta[!is.na(idx_chk)]
  if (all(is.na(test_row))) stop("FALLO: el guardado simulado quedo en NA. Parar AQUI.")
  cat(sprintf("    OK: %d betas con nombres, casan con COEF_NAMES, guardado simulado escribe %d valores.\n",
              length(f$beta), sum(!is.na(test_row))))
})

t_boot_global <- proc.time()
for (TAU in TAUS) {
  tau_key <- as.character(TAU)
  warm <- resultados_todos[[tau_key]]
  init <- list(gamma = log(warm$sigma), prec_cole = warm$prec_cole, prec_muni = warm$prec_muni)
  boot_f <- file.path("ckpt_saber11_boot", sprintf("boot_tau_%s.rds", gsub("\\.", "", tau_key)))
  
  boot_mat <- matrix(NA_real_, nrow = B_BOOT, ncol = length(COEF_NAMES),
                     dimnames = list(NULL, COEF_NAMES))
  start_b <- 1L
  if (file.exists(boot_f)) {
    boot_mat <- readRDS(boot_f)
    done <- which(!is.na(boot_mat[, "(Intercept)"]))
    start_b <- if (length(done) == 0) 1L else max(done) + 1L
    cat(sprintf(">>> tau=%.2f: reanuda en b=%d\n", TAU, start_b))
  }
  if (start_b > B_BOOT) { cat(sprintf(">>> tau=%.2f ya completo.\n", TAU)); next }
  
  for (b in start_b:B_BOOT) {
    t0 <- proc.time()
    bd  <- build_boot_data()
    fit <- tryCatch(em_inla_fit(bd, TAU, init = init, final_marginals = FALSE),
                    error = function(e) NULL)
    if (!is.null(fit)) {
      idx <- match(fit$beta_names, COEF_NAMES)     # [FIX B] usar beta_names
      boot_mat[b, idx[!is.na(idx)]] <- fit$beta[!is.na(idx)]
    }
    # On the first replicate, stop immediately if a fit ran but was not stored
    if (b == start_b && !is.null(fit) && all(is.na(boot_mat[b, ])))
      stop("FALLO: el refit corrio pero boot_mat[b,] quedo NA. Parar AQUI, no en b=200.")
    
    if (b %% CKPT_EVERY == 0 || b == B_BOOT) saveRDS(boot_mat, boot_f)
    el <- as.numeric((proc.time() - t0)["elapsed"])
    cat(sprintf("  [%s] tau=%.2f  b=%d/%d  iters=%s  guardados=%d  (%.1f min)\n",
                format(Sys.time(), "%H:%M:%S"), TAU, b, B_BOOT,
                if (is.null(fit)) "FAIL" else as.character(fit$n_iter),
                sum(!is.na(boot_mat[b, ])), el/60))
  }
  saveRDS(boot_mat, boot_f)
  # When closing a tau, require non-NA rows
  if (sum(!is.na(boot_mat[, "(Intercept)"])) == 0)
    stop(sprintf("FALLO: tau=%.2f termino sin ninguna replica guardada.", TAU))
}
cat(sprintf("\n[%s] Bootstrap total: %.1f min\n", format(Sys.time(), "%H:%M:%S"),
            as.numeric((proc.time() - t_boot_global)["elapsed"])/60))

# Bootstrap intervals
stz_boot <- function(boot_mat, prefijo, niveles) {
  cols <- grep(paste0("^", prefijo), colnames(boot_mat))
  M <- boot_mat[, cols, drop = FALSE]
  full <- cbind(M, -rowSums(M)); colnames(full) <- niveles; full
}

resumen_ic <- list()
for (TAU in TAUS) {
  tau_key <- as.character(TAU)
  boot_f <- file.path("ckpt_saber11_boot", sprintf("boot_tau_%s.rds", gsub("\\.","",tau_key)))
  boot_mat <- readRDS(boot_f)
  ran <- !is.na(boot_mat[, "(Intercept)"]); ok <- boot_mat[ran, , drop = FALSE]
  n_complete <- if (nrow(ok)) sum(rowSums(!is.na(ok)) == ncol(ok)) else 0L
  cat(sprintf("\n=== tau=%.2f: %d/%d refits OK (%d completos) ===\n", TAU, nrow(ok), B_BOOT, n_complete))
  if (nrow(ok) == 0) { resumen_ic[[tau_key]] <- list(boot_ok = ok, ic_fixed = NULL); next }
  ic_fixed <- t(apply(ok, 2, quantile, probs = c(ALPHA/2, 1-ALPHA/2), names = FALSE, na.rm = TRUE))
  colnames(ic_fixed) <- c("lo","hi")
  resumen_ic[[tau_key]] <- list(boot_ok = ok, ic_fixed = ic_fixed)
}
saveRDS(resumen_ic, "resultados_saber11_bootstrap_IC.rds")

# Figures (bands = bootstrap percentiles)
extract_partial_boot <- function(prefix, niveles_en) {
  do.call(rbind, lapply(names(resultados_todos), function(tau_key) {
    fijos <- resultados_todos[[tau_key]]$fit$summary.fixed
    b0 <- fijos["(Intercept)", "mean"]
    idx <- grep(paste0("^", prefix), rownames(fijos)); betas <- fijos[idx, "mean"]
    eff_pt <- c(betas, -sum(betas))
    ok <- resumen_ic[[tau_key]]$boot_ok
    if (is.null(ok) || nrow(ok) == 0) { lo <- hi <- rep(NA_real_, length(niveles_en)) }
    else {
      fitted_rep <- sweep(stz_boot(ok, prefix, niveles_en), 1, ok[, "(Intercept)"], "+")
      qs <- apply(fitted_rep, 2, quantile, probs = c(ALPHA/2, 1-ALPHA/2), names = FALSE, na.rm = TRUE)
      lo <- qs[1, ]; hi <- qs[2, ]
    }
    data.frame(tau = as.numeric(tau_key), level = seq_along(niveles_en),
               fitted = b0 + eff_pt, lo = lo, hi = hi)
  }))
}

make_qplot <- function(df_coef, title, xlab, x_labels) {
  tau_sorted <- sort(unique(df_coef$tau))
  df_coef$tau_label <- factor(sprintf("%.2f", df_coef$tau), levels = sprintf("%.2f", tau_sorted))
  tau_expr <- setNames(parse(text = paste0("tau == ", sprintf("%.2f", tau_sorted))), sprintf("%.2f", tau_sorted))
  ggplot(df_coef, aes(level, fitted, color = tau_label, fill = tau_label, group = tau_label)) +
    geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.15, color = NA) +
    geom_line(linewidth = 0.9) + geom_point(size = 2.8) +
    scale_x_continuous(breaks = seq_along(x_labels), labels = x_labels) +
    scale_color_viridis_d(option = "plasma", direction = -1, name = "Quantile", labels = tau_expr) +
    scale_fill_viridis_d (option = "plasma", direction = -1, name = "Quantile", labels = tau_expr) +
    labs(title = title,
         subtitle = "Partial effects (intercept + effect); bands = 95% cluster-bootstrap intervals",
         x = xlab, y = "Adjusted global score (Saber 11)") +
    theme_bw(base_size = 13) +
    theme(legend.position = "right", axis.text.x = element_text(angle = 25, hjust = 1),
          plot.title = element_text(face = "bold", size = 12),
          plot.subtitle = element_text(size = 10, color = "grey40"))
}

covariates <- list(
  list(prefix="educ_madre", en=c("None","Primary","Secondary","Technical","Professional","Postgraduate"),
       title="Adjusted score quantiles by mother's education", xlab="Mother's education"),
  list(prefix="educ_padre", en=c("None","Primary","Secondary","Technical","Professional","Postgraduate"),
       title="Adjusted score quantiles by father's education", xlab="Father's education"),
  list(prefix="internet", en=c("No","Yes"),
       title="Adjusted score quantiles by internet access", xlab="Internet access"),
  list(prefix="horas", en=c("Does not work","Works"),
       title="Adjusted score quantiles by work status", xlab="Work status"),
  list(prefix="naturaleza", en=c("Private","Public"),
       title="Adjusted score quantiles by school type", xlab="School type")
)

cat("\n>>> Guardando graficos en plots_quantiles/\n")
for (cov in covariates) {
  df <- extract_partial_boot(cov$prefix, cov$en)
  p  <- make_qplot(df, cov$title, cov$xlab, cov$en)
  ggsave(file.path("plots_quantiles", paste0(cov$prefix, "_boot.pdf")), plot = p, width = 8, height = 5)
  cat(sprintf("    %s\n", cov$prefix))
}
cat(">>> Listo.\n")