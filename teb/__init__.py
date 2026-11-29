"""TEB v0.5: calibrated few-shot quantile prediction for many small groups.

core, baselines, crossfit, diagnostics   the verified code of v0.4 (exact posterior, EB fit, closed-form LOO,
                                         Gaussian mixed model, quantile regression)
family      the posterior mean as a family of few-shot rules, trained by leave-one-out pinball loss
pipeline    everything fitted on the other folds and the group summaries of every method
episodes    folds of groups and leave-one-out episodes
mshot       evaluation harnesses (m-shot task on real data, fixed split in simulations)
blackbox    GPBoost, gradient-boosted trees and embedding networks for the m-shot task
datasets    preparation of the real datasets
stats       pinball loss, conformal offsets, bootstrap over groups
"""
from .core import (C_GRID, DEFAULT_BINS, Groups, binned_quantiles, bin_of, check_loss, fit_eb, group_stat,
                   loo_residuals, posterior, select_c_delta)
from .baselines import lmm_fit, qr_fit, qr_smooth
from .family import (SIZE_CLASSES, ClassRule, FamilyRule, class_of, post_mean, post_mode, rule_linear,
                     rule_posterior, teb_start, train_class, train_family)
from .stats import conformal_offset, split_adjust

__version__ = "0.5.0"
