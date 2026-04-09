data {
  int<lower=1> N;
  int<lower=1> J_sch;
  int<lower=1> J_mun;
  int<lower=1, upper=J_sch> school_idx[N];
  int<lower=1, upper=J_mun> muni_idx[N];
  vector[N] x1;
  vector[N] x2;
  vector[N] y;
  real<lower=0, upper=1> tau;

  // Mapeo colegio -> municipio (para la jerarquia)
  int<lower=1> N2;                          // pares unicos (colegio, municipio)
  int<lower=1, upper=J_sch> col2[N2];
  int<lower=1, upper=J_mun> mun2[N2];
}

parameters {
  real beta0;
  real beta1;
  real beta2;

  vector[J_sch] alpha_raw;
  real<lower=0> sigma_cole;

  vector[J_mun] mu_mun;
  real mu_global;
  real<lower=0> sigma_global;

  real<lower=0> sigma;
}

transformed parameters {
  vector[J_sch] alpha;
  // Non-centered parameterization para colegios
  for (j in 1:N2)
    alpha[col2[j]] = mu_mun[mun2[j]] + sigma_cole * alpha_raw[col2[j]];
}

model {
  // Priors
  beta0        ~ normal(250, 100);
  beta1        ~ normal(0, 100);
  beta2        ~ normal(0, 100);

  mu_global    ~ normal(250, 100);
  sigma_global ~ cauchy(0, 25);
  sigma_cole   ~ cauchy(0, 25);
  sigma        ~ cauchy(0, 25);

  mu_mun       ~ normal(mu_global, sigma_global);
  alpha_raw    ~ std_normal();

  // Verosimilitud ALD (skew_double_exponential)
  for (i in 1:N)
    y[i] ~ skew_double_exponential(
              beta0 + beta1 * x1[i] + beta2 * x2[i] + alpha[school_idx[i]],
              2 * sigma, tau);
}

generated quantities {
  real sd_cole = sigma_cole;
  real sd_mun  = sigma_global;
}
