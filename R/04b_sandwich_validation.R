# Valida correctores sandwich para los IC de EM-INLA contra las 100 replicas MC
# guardadas en _local/checkpoints/ckpt_cobertura_final/, sin re-ajustar nada.
#
# Variantes:
#   A "iid"          : bread = f_c X'X, meat = tau(1-tau) X'X          (Sriram/Powell iid)
#   B "cl_school_c"  : bread = f_c X'X, meat cluster-escuela, scores condicionales (y - mu_hat)
#   C "cl_school_m"  : bread = f_m X'X, meat cluster-escuela, scores marginales    (y - X beta)
#   D "cl_muni_m"    : idem C con cluster municipio
#   E "joint_school" : sandwich conjunto (Schur) sobre (beta,u_sch,u_mun), meat cluster-escuela
#   F "joint_muni"   : idem E con meat cluster-municipio
#
# E/F usan: f_c (kernel HK), sigma_ald ~ pinball medio, precisiones RE estimadas
# de los efectos de cluster implicitos en mu_hat - X beta_hat.
# Criticos t_{G-1} para variantes cluster; z para iid.

RDS_DIR <- "_local/checkpoints/ckpt_cobertura_final"
N_OBS <- 1000L; J_SCH <- 30L; J_MUN <- 10L
BETA0_TRUE <- 250; BETA1_TRUE <- 10; BETA2_TRUE <- -5
SD_SCH_TRUE <- 8; SD_MUN_TRUE <- 4
SIGMA_M1 <- 15; SCALE_M2 <- 3; SIGMA_BASE3 <- 10; DELTA_M3 <- 0.2
GAMMA0_M4 <- 2; GAMMA1_M4 <- 0.5
ESC <- c("M1","M2","M3","M4")

rald <- function(n, sigma, tau) {
  theta <- (1-2*tau)/(tau*(1-tau)); kappa2 <- 2/(tau*(1-tau))
  v <- rexp(n, rate = 1/sigma)
  theta*v + sqrt(sigma*kappa2*v)*rnorm(n)
}
generate_data <- function(scenario, N, J_sch, J_mun) {
  school_to_muni <- sample(1:J_mun, J_sch, replace = TRUE)
  school_idx <- sample(1:J_sch, N, replace = TRUE)
  muni_idx   <- school_to_muni[school_idx]
  x1 <- runif(N, 0, 2); x2 <- rnorm(N)
  u_sch <- rnorm(J_sch, 0, SD_SCH_TRUE); u_mun <- rnorm(J_mun, 0, SD_MUN_TRUE)
  eps <- switch(scenario,
    M1 = rnorm(N, 0, SIGMA_M1),
    M2 = rt(N, df = 3) * SCALE_M2,
    M3 = rnorm(N, 0, SIGMA_BASE3*(1 + DELTA_M3*x1)),
    M4 = rald(N, sigma = exp(GAMMA0_M4 + GAMMA1_M4*x1), tau = 0.5))
  y <- BETA0_TRUE + BETA1_TRUE*x1 + BETA2_TRUE*x2 + u_sch[school_idx] + u_mun[muni_idx] + eps
  data.frame(y=y, x1=x1, x2=x2, school_idx=school_idx, muni_idx=muni_idx)
}
get_true_betas <- function(scenario, tau) {
  b1 <- BETA1_TRUE; b2 <- BETA2_TRUE
  if (scenario=="M3") b1 <- BETA1_TRUE + SIGMA_BASE3*DELTA_M3*qnorm(tau)
  else if (scenario=="M4" && abs(tau-0.5) > 1e-9) b1 <- NA_real_
  # intercepto verdadero: beta0 + Q_tau(eps | x=0)
  b0 <- switch(scenario,
    M1 = BETA0_TRUE + SIGMA_M1*qnorm(tau),
    M2 = BETA0_TRUE + SCALE_M2*qt(tau, 3),
    M3 = BETA0_TRUE + SIGMA_BASE3*qnorm(tau),
    M4 = if (abs(tau-0.5) < 1e-9) BETA0_TRUE else NA_real_)
  c(beta0=b0, beta1=b1, beta2=b2)
}
pinball_loss <- function(y, q, tau) { u <- y - q; mean(u*(tau - (u<0))) }
scenario_seed <- function(s) switch(s, M1=11000L, M2=22000L, M3=33000L, M4=44000L)

# densidad en el cuantil via Hendricks-Koenker; bandwidth Hall-Sheather o Bofinger
fhat0 <- function(r, tau, n = length(r), bw = c("hs","bofinger")) {
  bw <- match.arg(bw)
  h <- if (bw == "hs") {
    z <- qnorm(0.975)
    n^(-1/3) * z^(2/3) *
      ((1.5 * dnorm(qnorm(tau))^2) / (2*qnorm(tau)^2 + 1))^(1/3)
  } else {
    n^(-1/5) * (4.5 * dnorm(qnorm(tau))^4 / (2*qnorm(tau)^2 + 1)^2)^(1/5)
  }
  lo <- max(tau - h, 1e-3); hi <- min(tau + h, 1 - 1e-3)
  qq <- quantile(r, c(lo, hi), names = FALSE, type = 7)
  sp <- (qq[2] - qq[1]) / (hi - lo)
  if (!is.finite(sp) || sp <= 0) return(NA_real_)
  1/sp
}

# sandwich marginal: bread = f0 X'X, meat iid o cluster
sandwich_var <- function(X, psi, f0, tau, cl = NULL) {
  Binv <- solve(f0 * crossprod(X))
  if (is.null(cl)) {
    M <- tau*(1-tau) * crossprod(X); G <- Inf
  } else {
    S <- rowsum(X * psi, cl); G <- nrow(S)
    M <- (G/(G-1)) * crossprod(S)
  }
  list(V = Binv %*% M %*% Binv, G = G)
}

# sandwich conjunto v2: meat = scores condicionales clusterizados + P (prior score)
#   Var(theta) = H^-1 (M_cond/sig^2 + P) H^-1,  H = kappa A'A + P,  kappa = f/sigma
# P entra a la meat porque el score del prior -tau*u tiene Var = tau^2 sig_u^2 = tau.
joint2_sandwich <- function(dat, X, psi_c, f_c, sigma_ald, cl, ce) {
  kap <- f_c / max(sigma_ald, 1e-8)
  Zs <- model.matrix(~ 0 + factor(dat$school_idx, levels = 1:J_SCH))
  Zm <- model.matrix(~ 0 + factor(dat$muni_idx,   levels = 1:J_MUN))
  A  <- cbind(X, Zs, Zm)
  # precisiones por punto fijo (mismas que shrink)
  c_s    <- tapply(ce, dat$school_idx, mean)
  m_of_s <- tapply(dat$muni_idx, dat$school_idx, function(z) z[1])
  u_m    <- tapply(c_s, m_of_s, mean)
  u_s    <- c_s - u_m[as.character(m_of_s)]
  n_s <- as.vector(table(dat$school_idx)); n_m <- as.vector(table(dat$muni_idx))
  fp <- function(u, n) {
    s2 <- max(mean(u^2), 1e-8)
    for (it in 1:25) {
      w <- n*kap / (n*kap + 1/s2)
      s2n <- max(mean(u^2 / pmax(w, 1e-6)), 1e-8)
      if (abs(s2n - s2)/s2 < 1e-6) { s2 <- s2n; break }
      s2 <- s2n
    }
    s2
  }
  tau_s <- 1/fp(as.numeric(u_s), n_s)
  tau_m <- 1/fp(as.numeric(u_m), n_m)
  P <- diag(c(rep(0, 3), rep(tau_s, J_SCH), rep(tau_m, J_MUN)))
  H <- kap * crossprod(A) + P
  Hinv <- solve(H)
  S <- rowsum(A * (psi_c / max(sigma_ald, 1e-8)), cl); G <- nrow(S)
  M <- (G/(G-1)) * crossprod(S) + P
  V <- (Hinv %*% M %*% Hinv)[1:3, 1:3]
  list(V = V, G = G)
}

# sandwich conjunto (Schur) sobre (beta, u_sch, u_mun)
joint_sandwich <- function(dat, X, psi_c, f_c, sigma_ald, cl) {
  Zs <- model.matrix(~ 0 + factor(dat$school_idx, levels = 1:J_SCH))
  Zm <- model.matrix(~ 0 + factor(dat$muni_idx,   levels = 1:J_MUN))
  A  <- cbind(X, Zs, Zm)                                   # n x 43
  # efectos de cluster implicitos: constantes dentro de escuela
  bh_eff <- dat$ce                                          # ce = mu_hat - X beta_hat
  sm <- unique(data.frame(s = dat$school_idx, m = dat$muni_idx, c = bh_eff))
  u_m <- tapply(sm$c, sm$m, mean)                           # efecto municipio
  u_m_full <- rep(0, J_MUN); u_m_full[as.integer(names(u_m))] <- u_m
  u_s_full <- rep(0, J_SCH)
  u_s_full[sm$s] <- sm$c - u_m_full[sm$m]                   # efecto escuela
  tau_s <- 1/max(mean(u_s_full[sm$s]^2), 1e-8)
  tau_m <- 1/max(mean(u_m_full[unique(sm$m)]^2), 1e-8)
  w <- f_c / max(sigma_ald, 1e-8)
  P <- diag(c(rep(0,3), rep(tau_s, J_SCH), rep(tau_m, J_MUN)))
  H <- w * crossprod(A) + P
  Hinv <- solve(H)
  S <- rowsum(A * (psi_c / max(sigma_ald,1e-8)), cl); G <- nrow(S)
  M <- (G/(G-1)) * crossprod(S)
  V <- (Hinv %*% M %*% Hinv)[1:3, 1:3]
  list(V = V, G = G)
}

# Sandwich consciente del shrinkage: meat condicional cluster + termino between
#   M = M_cond + f^2 [ sum_s (1-w_s) sig2_s T_s T_s' + sum_m (1-w_m) sig2_m T_m T_m' ]
#   w_g = n_g k/(n_g k + 1/sig2_g), k = f_c/sigma_ald;  sig2_g por punto fijo desde u_hat
shrink_sandwich <- function(dat, X, psi_c, f_c, sigma_ald, ce) {
  Binv <- solve(f_c * crossprod(X))
  Sc <- rowsum(X * psi_c, dat$school_idx); G <- nrow(Sc)
  M  <- (G/(G-1)) * crossprod(Sc)
  kap <- f_c / max(sigma_ald, 1e-8)
  # efectos por escuela / municipio desde ce = mu_hat - X beta
  # (todo en orden de id ordenado, igual que rowsum)
  c_s    <- tapply(ce, dat$school_idx, mean)                     # efecto por escuela
  m_of_s <- tapply(dat$muni_idx, dat$school_idx, function(z) z[1])
  u_m    <- tapply(c_s, m_of_s, mean)                            # efecto municipio
  u_s    <- c_s - u_m[as.character(m_of_s)]                      # desviacion escuela
  n_s <- as.vector(table(dat$school_idx))
  n_m <- as.vector(table(dat$muni_idx))
  # punto fijo para sig2 (escuela y municipio)
  fp <- function(u, n) {
    s2 <- max(mean(u^2), 1e-8)
    for (it in 1:25) {
      w  <- n*kap / (n*kap + 1/s2)
      s2n <- max(mean(u^2 / pmax(w, 1e-6)), 1e-8)
      if (abs(s2n - s2)/s2 < 1e-6) { s2 <- s2n; break }
      s2 <- s2n
    }
    list(s2 = s2, w = n*kap / (n*kap + 1/s2))
  }
  fs <- fp(as.numeric(u_s), n_s); fm <- fp(as.numeric(u_m), as.numeric(n_m))
  lam2_s <- fs$s2 * (1 - fs$w)                 # E[(u-uhat)^2] por escuela
  lam2_m <- fm$s2 * (1 - fm$w)
  Ts <- rowsum(X, dat$school_idx)              # filas: ids ordenados (= orden tapply)
  Tm <- rowsum(X, dat$muni_idx)
  M  <- M + f_c^2 * (crossprod(Ts * sqrt(lam2_s)) + crossprod(Tm * sqrt(lam2_m)))
  V  <- Binv %*% M %*% Binv
  # media de los RE no identificada: migra al intercepto sin shrinkage
  V[1,1] <- V[1,1] + fs$s2/length(u_s) + fm$s2/length(u_m)
  list(V = V, G = G)
}

variants <- c("iid","cl_school_c","cl_school_m","cl_muni_m","joint_school","joint_muni",
              "iid_bof","cl_school_c_bof","cl_school_m_bof","shrink_bof","joint2_bof")
rows <- list(); k <- 0L; n_mismatch <- 0L

for (esc in ESC) {
  res <- readRDS(file.path(RDS_DIR, sprintf("resultados_%s.rds", esc)))
  for (m in seq_along(res)) {
    r <- res[[m]]; if (is.null(r)) next
    RNGkind("L'Ecuyer-CMRG"); set.seed(scenario_seed(esc) + r$mc)
    dat <- generate_data(esc, N_OBS, J_SCH, J_MUN)
    X <- cbind(1, dat$x1, dat$x2)
    for (tk in names(r$res_taus)) {
      tau <- as.numeric(tk); pt <- r$res_taus[[tk]]
      if (is.null(pt) || all(is.na(pt$beta_hat)) || is.null(pt$mu_hat)) next
      pb <- pinball_loss(dat$y, pt$mu_hat, tau)
      if (!is.finite(pt$pinball) || abs(pb - pt$pinball) > 1e-8) {
        n_mismatch <- n_mismatch + 1L; next
      }
      bh <- pt$beta_hat
      r_c <- dat$y - pt$mu_hat
      xb  <- bh[1] + bh[2]*dat$x1 + bh[3]*dat$x2
      r_m <- dat$y - xb; r_m <- r_m - quantile(r_m, tau, names = FALSE)
      dat$ce <- pt$mu_hat - xb                              # efectos de cluster
      f_c <- fhat0(r_c, tau); f_m <- fhat0(r_m, tau)
      f_cb <- fhat0(r_c, tau, bw = "bofinger")
      f_mb <- fhat0(r_m, tau, bw = "bofinger")
      psi_c <- tau - (r_c < 0); psi_m <- tau - (r_m < 0)

      for (v in variants) {
        sv <- tryCatch(switch(v,
          iid          = if (is.finite(f_c)) sandwich_var(X, psi_c, f_c, tau, NULL),
          cl_school_c  = if (is.finite(f_c)) sandwich_var(X, psi_c, f_c, tau, dat$school_idx),
          cl_school_m  = if (is.finite(f_m)) sandwich_var(X, psi_m, f_m, tau, dat$school_idx),
          cl_muni_m    = if (is.finite(f_m)) sandwich_var(X, psi_m, f_m, tau, dat$muni_idx),
          joint_school = if (is.finite(f_c)) joint_sandwich(dat, X, psi_c, f_c, pt$pinball, dat$school_idx),
          joint_muni   = if (is.finite(f_c)) joint_sandwich(dat, X, psi_c, f_c, pt$pinball, dat$muni_idx),
          iid_bof      = if (is.finite(f_cb)) sandwich_var(X, psi_c, f_cb, tau, NULL),
          cl_school_c_bof = if (is.finite(f_cb)) sandwich_var(X, psi_c, f_cb, tau, dat$school_idx),
          cl_school_m_bof = if (is.finite(f_mb)) sandwich_var(X, psi_m, f_mb, tau, dat$school_idx),
          shrink_bof   = if (is.finite(f_cb))
            shrink_sandwich(dat, X, psi_c, f_cb, pt$pinball, dat$ce),
          joint2_bof   = if (is.finite(f_cb))
            joint2_sandwich(dat, X, psi_c, f_cb, pt$pinball, dat$school_idx, dat$ce)),
          error = function(e) { cat("ERR", v, ":", conditionMessage(e), "\n"); NULL })
        if (is.null(sv)) next
        se <- sqrt(pmax(diag(sv$V), 0))
        crit <- if (is.finite(sv$G)) qt(0.975, df = sv$G - 1) else qnorm(0.975)
        k <- k + 1L
        fd <- pt$full_dist
        ic_b0_boot <- if (!is.null(fd)) quantile(fd[,1], c(.025,.975), na.rm=TRUE)
                      else c(NA_real_, NA_real_)
        rows[[k]] <- data.frame(
          scenario = esc, tau = tau, mc = r$mc, variant = v,
          b0 = unname(bh[1]), b1 = unname(bh[2]), b2 = unname(bh[3]),
          se_b0 = se[1], se_b1 = se[2], se_b2 = se[3], crit = crit,
          sd_b1_boot = pt$sd_b1, sd_b2_boot = pt$sd_b2,
          lo_b0_boot = ic_b0_boot[1], hi_b0_boot = ic_b0_boot[2],
          lo_b1_boot = pt$ic_b1[1], hi_b1_boot = pt$ic_b1[2],
          lo_b2_boot = pt$ic_b2[1], hi_b2_boot = pt$ic_b2[2])
      }
    }
  }
  cat(sprintf("%s listo (%d filas)\n", esc, k))
}
cat(sprintf("Mismatches de regeneracion: %d\n", n_mismatch))

d <- do.call(rbind, rows)
saveRDS(d, file.path(dirname(RDS_DIR), "sandwich_validation_raw.rds"))

summ <- do.call(rbind, by(d, list(d$scenario, d$tau, d$variant), function(s) {
  esc <- s$scenario[1]; tau <- s$tau[1]
  tb  <- get_true_betas(esc, tau)
  covk <- function(bk, sek, tbk) if (!is.na(tbk))
    mean(abs(bk - tbk) <= s$crit * sek) else NA_real_
  cov_boot <- function(lo, hi, tbk) if (!is.na(tbk))
    mean(lo <= tbk & tbk <= hi, na.rm = TRUE) else NA_real_
  data.frame(scenario = esc, tau = tau, variant = s$variant[1], n = nrow(s),
    cov_b0 = round(100*covk(s$b0, s$se_b0, tb["beta0"]), 1),
    cov_b1 = round(100*covk(s$b1, s$se_b1, tb["beta1"]), 1),
    cov_b2 = round(100*covk(s$b2, s$se_b2, tb["beta2"]), 1),
    len_b0 = round(mean(2*s$crit*s$se_b0), 2),
    len_b1 = round(mean(2*s$crit*s$se_b1), 2),
    len_b2 = round(mean(2*s$crit*s$se_b2), 2),
    cov_b0_boot = round(100*cov_boot(s$lo_b0_boot, s$hi_b0_boot, tb["beta0"]), 1),
    cov_b1_boot = round(100*cov_boot(s$lo_b1_boot, s$hi_b1_boot, tb["beta1"]), 1),
    cov_b2_boot = round(100*cov_boot(s$lo_b2_boot, s$hi_b2_boot, tb["beta2"]), 1),
    len_b0_boot = round(mean(s$hi_b0_boot - s$lo_b0_boot, na.rm = TRUE), 2),
    len_b1_boot = round(mean(s$hi_b1_boot - s$lo_b1_boot, na.rm = TRUE), 2),
    len_b2_boot = round(mean(s$hi_b2_boot - s$lo_b2_boot, na.rm = TRUE), 2),
    ratio_se_b1 = round(mean(s$se_b1)/sd(s$b1), 2),
    ratio_se_b2 = round(mean(s$se_b2)/sd(s$b2), 2))
}))
summ <- summ[order(summ$scenario, summ$tau, match(summ$variant, variants)), ]
write.csv(summ, file.path(dirname(RDS_DIR), "sandwich_validation_resumen.csv"), row.names = FALSE)
cat("\nCobertura 95% (100 MC); ratio = SE medio / SD Monte Carlo\n\n")
print(summ, row.names = FALSE)
