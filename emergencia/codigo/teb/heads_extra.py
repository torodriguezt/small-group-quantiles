"""Competitors of the trained family as heads on a given backbone, added on 1 Dec 2026 for experiments/run_addon2.py.

A head receives the residuals of the support of a group and returns the adjustment of the prediction. All the
heads here are trained on the same leave-one-out episodes as the family and get the same offsets afterwards.

  aurora_heads     Aurora (Ignatiadis et al. 2023) with the pinball loss, as in teb.pipeline: per support size, a
                   linear quantile regression on the order statistics, and its k-nearest-neighbour version
  teb_head         tempered empirical Bayes on the residuals: intercept-only quantile mixed model by exact marginal
                   likelihood, posterior mean with one temperature chosen by leave-one-out
  train_deepset    a permutation-invariant network (Deep Sets, Zaheer et al. 2017) of the support:
                       q(r_1..r_m) = rho( mean_i phi(r_i), 1/m ),
                   trained with the pinball loss over all support sizes at once. It is the amortized few-shot
                   learner without a parametric form: the same task as the family, with a free shape.

The t rule and the boosting rule on order statistics already exist (teb.rules_extra.train_t, train_gbm) and take
any pair of residual arrays, so they need nothing new to run on another backbone.

Status: train_deepset was executed on synthetic episodes (tests/test_addon2.py); aurora_heads and teb_head were
NOT executed.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .stats import check_loss


# ------------------------------------------------------------------------------------------------ Aurora
def aurora_heads(ep, sup, qry, gid, tau, rng, sizes):
    """(linear, knn): two functions S -> summary, for the support sizes of `sizes` that have episodes.
    sup, qry: per-row residuals that summarize the support and score the query. A size without episodes gets 0."""
    from .baselines import qr_smooth
    from .pipeline import fit_knn_quantile
    lin, knn = {}, {}
    for m in sizes:
        if m not in ep:
            continue
        S, q = ep[m]
        srt = np.sort(sup[S], axis=1)
        lin[m] = qr_smooth(np.column_stack([np.ones(q.size), srt]), qry[q], tau)
        knn[m] = fit_knn_quantile(srt, qry[q], gid[q], tau, rng)

    def lin_summ(S):
        S = np.asarray(S)
        co = lin.get(S.shape[1])
        return np.zeros(S.shape[0]) if co is None else co[0] + np.sort(sup[S], axis=1) @ co[1:]

    def knn_summ(S):
        S = np.asarray(S)
        k = knn.get(S.shape[1])
        return np.zeros(S.shape[0]) if k is None else k.predict(np.sort(sup[S], axis=1))

    return lin_summ, knn_summ


# ------------------------------------------------------------------------------------------------ tempered EB
def teb_head(res, gid, fit_rows, tau, maxiter=400):
    """Tempered EB on the residuals `res` of a backbone. Returns (query residuals, S -> summary, description)."""
    from .core import C_GRID, Groups, fit_eb
    from .crossfit import select_c_sizeoffsets
    from .family import post_mean
    res = np.asarray(res, float)
    ones = np.ones((res.size, 1))
    groups = Groups(gid, fit_rows)
    eb = fit_eb(res, ones, groups, tau, maxiter=maxiter)
    ra = res - float(eb["beta"][0])
    sig, s2 = float(eb["sigma"]), float(eb["s2"])
    c = float(select_c_sizeoffsets(ra, groups, tau, sig, s2, C_GRID, 5)["c"])
    return ra, (lambda S: post_mean(ra[np.asarray(S)], tau, c * sig, s2)), dict(sigma=sig, s2=s2, c=c,
                                                                              converged=bool(eb["converged"]))


# ------------------------------------------------------------------------------------------------ Deep Sets
class DeepSetRule:
    """q(r) = scale * rho(mean_i phi(r_i / scale), 1 / m). Holds the trained torch modules."""

    def __init__(self, tau, scale, phi, rho, criterion, epochs, pooling="mean"):
        self.tau, self.scale, self.phi, self.rho, self.pooling = float(tau), float(scale), phi, rho, pooling
        self.criterion, self.epochs = float(criterion), int(epochs)

    def predict(self, R):
        import torch
        R = np.atleast_2d(np.asarray(R, float))
        with torch.no_grad():
            out = _forward(self.phi, self.rho, torch.as_tensor(R / self.scale, dtype=torch.float32), self.pooling)
        return self.scale * out.numpy().astype(float)

    def describe(self):
        out = dict(scale=self.scale, criterion=self.criterion, epochs=self.epochs)
        if getattr(self, "setting", None) is not None:
            out.update(setting=self.setting, grid=getattr(self, "grid_log", None))
        return out


def _forward(phi, rho, R, pooling="mean"):
    """rho of the pooled embedding of the rows and 1/m. pooling "mean" (Zaheer et al.), or "mmm": mean, max and min
    of the embedded rows side by side, which lets the network reach the extremes of the support directly."""
    import torch
    b, m = R.shape
    H = phi(R.reshape(b * m, 1)).reshape(b, m, -1)
    h = H.mean(dim=1) if pooling == "mean" else torch.cat([H.mean(dim=1), H.max(dim=1).values, H.min(dim=1).values], dim=1)
    return rho(torch.cat([h, torch.full((b, 1), 1.0 / m)], dim=1)).squeeze(1)


def train_deepset(ep, tau, scale, groups: Optional[Dict[int, np.ndarray]] = None, rng=None, hidden=32, epochs=200,
                  patience=15, batch=512, lr=2e-3, weight_decay=1e-5, max_ep=6000, pooling="mean") -> DeepSetRule:
    """ep: dict m -> (S, q) with the RESIDUALS of the supports, shape (E, m), and of the queries, shape (E,).
    groups: dict m -> group label of each episode; a fifth of the GROUPS is held out for early stopping (episodes
    of one group share rows). The loss is the mean over the support sizes of the mean pinball loss, the criterion
    of the family without the offsets (they are added afterwards, as for every method). Raises ImportError
    without torch."""
    import torch
    from torch import nn
    rng = np.random.default_rng(0) if rng is None else rng
    scale = float(scale) if scale > 0 else 1.0
    torch.manual_seed(int(rng.integers(0, 2 ** 31 - 1)))
    torch.set_num_threads(1)
    tr, va = {}, {}
    all_groups = np.unique(np.concatenate([np.asarray(g) for g in groups.values()])) if groups else None
    held = set(all_groups[rng.random(all_groups.size) < 0.2].tolist()) if all_groups is not None else None
    for m in sorted(ep):
        S, q = np.asarray(ep[m][0], float) / scale, np.asarray(ep[m][1], float) / scale
        g = np.asarray(groups[m]) if groups and m in groups else None
        if q.size > max_ep:
            sel = rng.choice(q.size, max_ep, replace=False)
            S, q, g = S[sel], q[sel], (None if g is None else g[sel])
        if q.size < 50:
            continue
        v = np.array([x in held for x in g.tolist()]) if g is not None else rng.random(q.size) < 0.2
        if v.sum() < 10 or (~v).sum() < 40:
            v = np.zeros(q.size, bool)
        to = lambda a: torch.as_tensor(a, dtype=torch.float32)             # noqa: E731
        tr[m] = (to(S[~v]), to(q[~v]))
        if v.any():
            va[m] = (to(S[v]), to(q[v]))
    if not tr:
        raise ValueError("train_deepset: no support size has enough episodes")
    phi = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
    rho = nn.Sequential(nn.Linear((hidden if pooling == "mean" else 3 * hidden) + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    params = list(phi.parameters()) + list(rho.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

    def pinball(pred, target):
        e = target - pred
        return torch.mean(torch.maximum(tau * e, (tau - 1.0) * e))

    def evaluate(sets):
        with torch.no_grad():
            return float(np.mean([pinball(_forward(phi, rho, S, pooling), q).item() for S, q in sets.values()]))

    best, best_state, bad, done = np.inf, None, 0, 0
    for epoch in range(epochs):
        for m, (S, q) in tr.items():
            perm = torch.as_tensor(rng.permutation(q.shape[0]))
            for i in range(0, q.shape[0], batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                pinball(_forward(phi, rho, S[idx], pooling), q[idx]).backward()
                opt.step()
        done = epoch + 1
        score = evaluate(va if va else tr)
        if score < best - 1e-6:
            best, bad = score, 0
            best_state = [p.detach().clone() for p in params]
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        with torch.no_grad():
            for p, b in zip(params, best_state):
                p.copy_(b)
    return DeepSetRule(tau, scale, phi, rho, best * scale, done, pooling)


DEEPSET_GRID = tuple(dict(hidden=h, lr=lr, weight_decay=wd, pooling=pl) for pl in ("mean", "mmm") for h in (32, 128)
                     for lr in (1e-3, 3e-3) for wd in (1e-5, 1e-3))


def train_deepset_tuned(ep, tau, scale, groups=None, rng=None, grid=DEEPSET_GRID, **kw) -> DeepSetRule:
    """train_deepset for every setting of `grid` (pooling, width, step, weight decay: 16), keeping the one with the smallest
    pinball loss on the held-out groups that stop the training (the same fifth of the groups for every setting).
    Added on 3 Dec 2026 so that Deep Sets is not compared in a single configuration."""
    rng = np.random.default_rng(0) if rng is None else rng
    seed = int(rng.integers(0, 2 ** 31 - 1))
    best, log = None, []
    for setting in grid:
        rule = train_deepset(ep, tau, scale, groups=groups, rng=np.random.default_rng(seed), **{**kw, **setting})
        log.append(dict(setting, criterion=rule.criterion, epochs=rule.epochs))
        if best is None or rule.criterion < best.criterion:
            best = rule
            best.setting = dict(setting)
    best.grid_log = log
    return best


def offset_loss(e, tau):
    """Mean pinball loss of the errors e after their best common shift (for quick checks)."""
    e = np.asarray(e, float)
    return float(np.mean(check_loss(e - np.quantile(e, tau), tau)))
