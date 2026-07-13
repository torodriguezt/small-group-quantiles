# Master script to reproduce the results in
#   "Scalable Bayesian Quantile Regression via EM and INLA: The EM-INLA Algorithm"
#
# Run from the repository root:  Rscript reproduce.R
# Each stage is independent and writes its outputs (CSV / RData / PDF) to the
# working directory; heavy artifacts are git-ignored. Toggle the stages you
# want below. Approximate wall-clock times are for an Intel i5-13600K, 32 GB.

stages <- c(
  validation_software = TRUE,   # Table: single-level EM-INLA vs qrLMM / lqmm   (~heavy: qrLMM)
  comparison_methods  = TRUE,   # Tables: EM-INLA vs EQREM vs HMC (two-level)    (~HMC is the cost)
  gibbs_vs_hmc        = TRUE,   # Gibbs sampler benchmark, comparable to HMC     (~30-50 min)
  coverage_bootstrap  = TRUE,   # Table: naive vs cluster-bootstrap coverage     (~hours)
  scaling             = TRUE,   # Tables + figure: runtime scaling               (~hours)
  application         = FALSE,  # Saber 11 fit + bootstrap (needs raw data)      (~43 h)
  figures             = FALSE   # Application coefficient-path and forest plots  (fast; needs application outputs)
)

run <- function(path) {
  message("\n==== ", path, "  (", format(Sys.time(), "%H:%M:%S"), ") ====")
  source(path, chdir = FALSE)
}

if (stages["validation_software"]) run("R/01_validation_software.R")
if (stages["comparison_methods"])  run("R/02_comparison_methods.R")
if (stages["gibbs_vs_hmc"])        run("R/03_gibbs_vs_hmc.R")
if (stages["coverage_bootstrap"])  run("R/04_coverage_bootstrap.R")
if (stages["scaling"]) {
  run("R/05a_scaling_samplesize.R")
  run("R/05b_scaling_latent.R")
  run("R/05c_scaling_figures.R")
}
if (stages["application"]) {
  # Requires the raw ICFES microdata file SB11_20232.TXT in the working directory.
  run("R/06_application_saber11.R")
}
if (stages["figures"]) {
  run("R/07a_application_extract.R")   # summary_fixed_saber11.rds from the fitted objects
  run("R/07b_coefficient_paths.R")     # coefficient_paths_{selected,full}.pdf
  run("R/07c_forest_plots.R")          # forest_plot_{selected,full}.pdf
}

message("\nDone. Outputs written to the working directory.")
