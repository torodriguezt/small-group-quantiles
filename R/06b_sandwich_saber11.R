# Sandwich cluster (municipio) para los efectos fijos de Saber 11, comparado
# contra el cluster bootstrap ya calculado (B=200). No re-ajusta nada:
# usa los checkpoints tau_*.RData (fit INLA final con mu_hat) + datos crudos.
#
# SE_sandwich: bread = f_c * X'X (Hendricks-Koenker, bandwidth Bofinger),
#              meat  = (G/(G-1)) sum_g S_g S_g',  S_g = sum_{i in muni g} psi_i x_i
# (misma construccion validada en simulacion: ~94% cobertura, igual al bootstrap)

suppressPackageStartupMessages(library(Matrix))
DATA_TXT <- "_local/data/SB11_20232.TXT"
CKPT_DIR <- "_local/checkpoints/ckpt_saber11"
BOOT_DIR <- "_local/checkpoints/ckpt_saber11_boot"
TAUS     <- c(0.10, 0.25, 0.50, 0.75, 0.90)

# ---- preprocesamiento identico a R/06_application_saber11.R ----
cat("Leyendo", DATA_TXT, "...\n")
datos <- as.data.frame(readr::read_delim(DATA_TXT, delim = "¬",
                                         quote = "", show_col_types = FALSE))
vars_req <- c("FAMI_TIENEINTERNET","FAMI_ESTRATOVIVIENDA","ESTU_HORASSEMANATRABAJA",
              "FAMI_EDUCACIONMADRE","FAMI_EDUCACIONPADRE","PUNT_GLOBAL",
              "COLE_CODIGO_ICFES","COLE_COD_MCPIO_UBICACION","COLE_NATURALEZA")
for (v in vars_req) datos <- datos[!is.na(datos[[v]]) & datos[[v]] != "", ]
datos <- datos[!datos$FAMI_EDUCACIONMADRE %in% c("No sabe","No Aplica") &
                 !datos$FAMI_EDUCACIONPADRE %in% c("No sabe","No Aplica"), ]
datos <- datos[datos$FAMI_ESTRATOVIVIENDA != "Sin Estrato", ]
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
  else if (nivel %in% c("Técnica o tecnológica completa",
                        "Técnica o tecnológica incompleta")) return("Tecnica")
  else if (nivel %in% c("Educación profesional completa",
                        "Educación profesional incompleta")) return("Profesional")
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
N <- nrow(datos)
cat(sprintf("N=%d estudiantes, %d colegios, %d municipios\n",
            N, length(coles_unicos), length(munis_unicos)))

# contrastes sum-to-zero, identicos a R/06_application_saber11.R (linea 83)
FACT_VARS <- c("estrato","internet","horas","educ_madre","educ_padre","naturaleza")
for (v in FACT_VARS) contrasts(datos[[v]]) <- contr.sum(levels(datos[[v]]))
X <- model.matrix(~ 1 + estrato + internet + horas + educ_madre + educ_padre + naturaleza,
                  data = datos)
cat("X:", nrow(X), "x", ncol(X), " cols:", paste(colnames(X), collapse=", "), "\n\n")

fhat0_bof <- function(r, tau, n = length(r)) {
  h  <- n^(-1/5) * (4.5 * dnorm(qnorm(tau))^4 / (2*qnorm(tau)^2 + 1)^2)^(1/5)
  lo <- max(tau - h, 1e-4); hi <- min(tau + h, 1 - 1e-4)
  qq <- quantile(r, c(lo, hi), names = FALSE, type = 7)
  (hi - lo) / (qq[2] - qq[1])
}

XtX <- crossprod(X)
out <- list()

for (tau in TAUS) {
  tk <- gsub("\\.", "", sprintf("%g", tau))       # 0.1->01, 0.25->025, 0.5->05...
  ck <- file.path(CKPT_DIR, sprintf("tau_%s.RData", tk))
  cat(sprintf("=== tau=%.2f  (%s) ===\n", tau, basename(ck)))
  e <- new.env(); load(ck, envir = e)
  fx     <- e$res$fit$summary.fixed
  beta   <- setNames(fx[, "mean"], rownames(fx))
  mu_hat <- e$res$fit$summary.fitted.values$mean
  prec_cole <- e$res$prec_cole; prec_muni <- e$res$prec_muni
  sigma_ald <- e$res$sigma
  rm(e); invisible(gc())
  cat(sprintf("  sigma_ald=%.3f  sd_cole=%.2f  sd_muni=%.2f\n",
              sigma_ald, sqrt(1/prec_cole), sqrt(1/prec_muni)))
  cat(sprintf("  %d efectos fijos: %s ...\n", length(beta),
              paste(head(names(beta), 4), collapse=", ")))
  stopifnot(length(mu_hat) == N)

  r_c <- datos$y - mu_hat
  cat(sprintf("  chequeo: cuantil tau de residuos = %.4f (debe ser ~0)\n",
              quantile(r_c, tau, names = FALSE)))
  # version condicional (solo valida para covariables que varian dentro de cluster)
  f_c  <- fhat0_bof(r_c, tau)
  psi  <- tau - (r_c < 0)
  Binv <- solve(f_c * XtX)
  S    <- rowsum(X * psi, datos$muni_idx)
  G    <- nrow(S)
  M    <- (G/(G-1)) * crossprod(S)
  V    <- Binv %*% M %*% Binv
  se_sw <- sqrt(diag(V))
  crit  <- qt(0.975, df = G - 1)
  # version marginal (valida para intercepto y covariables de nivel cluster)
  xb   <- as.numeric(X %*% beta)
  r_m  <- datos$y - xb
  r_m  <- r_m - quantile(r_m, tau, names = FALSE)
  f_m  <- fhat0_bof(r_m, tau)
  psim <- tau - (r_m < 0)
  Binv_m <- solve(f_m * XtX)
  Sm     <- rowsum(X * psim, datos$muni_idx)
  Mm     <- (G/(G-1)) * crossprod(Sm)
  Vm     <- Binv_m %*% Mm %*% Binv_m
  se_sw_m <- sqrt(diag(Vm))
  # version shrinkage-aware: meat condicional + leftover de RE
  #   lam2_g = varianza posterior del RE = 1/(n_g*kappa + prec_g)
  #   + termino de media no identificada en el intercepto: sig2_s/G_s + sig2_m/G_m
  kap <- f_c / sigma_ald
  n_s <- as.numeric(table(datos$cole_idx)); G_s <- length(n_s)
  n_m <- as.numeric(table(datos$muni_idx)); G_m <- length(n_m)
  lam2_s <- 1/(n_s*kap + prec_cole)
  lam2_m <- 1/(n_m*kap + prec_muni)
  Ts <- rowsum(X, datos$cole_idx)
  Tm <- rowsum(X, datos$muni_idx)
  Mb <- f_c^2 * (crossprod(Ts * sqrt(lam2_s)) + crossprod(Tm * sqrt(lam2_m)))
  Vs <- Binv %*% (M + Mb) %*% Binv
  Vs[1,1] <- Vs[1,1] + (1/prec_cole)/G_s + (1/prec_muni)/G_m
  se_shr <- sqrt(diag(Vs))
  # version joint2 (sparse): Var(beta) = bloque beta de H^-1 (M_cond/sig^2 + P) H^-1
  #   H = kappa A'A + P,  A = [X Zs Zm],  P = prior score meat
  p_all <- 19L + G_s + G_m
  Zs <- sparseMatrix(i = seq_len(N), j = datos$cole_idx, x = 1, dims = c(N, G_s))
  Zm <- sparseMatrix(i = seq_len(N), j = datos$muni_idx, x = 1, dims = c(N, G_m))
  A  <- cbind(Matrix(X, sparse = TRUE), Zs, Zm)
  Pd <- Diagonal(x = c(rep(0, 19), rep(prec_cole, G_s), rep(prec_muni, G_m)))
  H  <- kap * crossprod(A) + Pd
  E  <- sparseMatrix(i = 1:19, j = 1:19, x = 1, dims = c(p_all, 19))
  W  <- solve(H, E)                                     # H^-1 en las columnas beta
  Sc <- crossprod(sparseMatrix(i = seq_len(N), j = datos$muni_idx, x = 1,
                               dims = c(N, G_m)),
                  A * (psi / sigma_ald))                # G_m x p: sumas de score
  Mj <- (G_m/(G_m-1)) * crossprod(Sc) + Pd
  Vj <- as.matrix(t(W) %*% Mj %*% W)
  se_j2 <- sqrt(pmax(diag(Vj), 0))

  # bootstrap guardado
  bm <- readRDS(file.path(BOOT_DIR, sprintf("boot_tau_%s.rds", tk)))
  sd_boot <- apply(bm, 2, sd, na.rm = TRUE)
  ic_boot <- t(apply(bm, 2, quantile, probs = c(.025,.975), na.rm = TRUE))

  # alinear por posicion (misma formula => mismo orden de disenio)
  stopifnot(length(se_sw) == length(sd_boot), length(beta) == length(se_sw))
  cat("  nombres INLA :", paste(names(beta), collapse=", "), "\n")
  b <- as.numeric(beta)
  tab <- data.frame(
    coef       = colnames(bm),
    beta       = round(b, 3),
    se_cond    = round(se_sw, 4),
    se_j2      = round(se_j2, 4),
    se_marg    = round(se_sw_m, 4),
    sd_boot    = round(unname(sd_boot), 4),
    ratio_c    = round(se_sw   / unname(sd_boot), 2),
    ratio_j    = round(se_j2   / unname(sd_boot), 2),
    ratio_m    = round(se_sw_m / unname(sd_boot), 2),
    lo_j       = round(b - crit*se_j2, 3),
    hi_j       = round(b + crit*se_j2, 3),
    lo_boot    = round(ic_boot[,1], 3),
    hi_boot    = round(ic_boot[,2], 3))
  print(tab, row.names = FALSE)
  cat(sprintf("  ratios (mediana): cond=%.2f | joint2=%.2f [%.2f, %.2f] | marg=%.2f\n\n",
              median(tab$ratio_c), median(tab$ratio_j),
              min(tab$ratio_j), max(tab$ratio_j), median(tab$ratio_m)))
  rownames(V)  <- colnames(V)  <- colnames(X)
  rownames(Vm) <- colnames(Vm) <- colnames(X)
  rownames(Vj) <- colnames(Vj) <- colnames(X)
  out[[sprintf("%g", tau)]] <- list(tab = tab, V_cond = V, V_marg = Vm,
                                    V_shr = Vj, beta = beta, crit = crit,
                                    f_c = f_c, f_m = f_m, G = G)
}

saveRDS(out, "_local/checkpoints/sandwich_saber11_comparacion.rds")
cat("Guardado en _local/checkpoints/sandwich_saber11_comparacion.rds\n")
