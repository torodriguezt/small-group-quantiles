"""Heads that answer the second simulated review (written on 3 Dec 2026), for experiments/run_addon2.py with
TEB_ADDON2_COV=1 (or TEB_ADDON2_ONLY=cov) and for experiments/learning_curve.py.

Every head works on the residuals of a backbone, is trained on the fitting folds and gets the same conformal offsets as
the family afterwards. What each one answers:

  SetHead (train_set_head)     the flexible rival that uses the covariates of the support (reviewer 3, question 1):
                               a small Set Transformer / attentive neural process. Each support row is a token built
                               from its covariates, their difference with those of the query and its residual; one
                               self-attention block over the tokens, then the query attends to them. With
                               use_x=False it sees the residuals only (a Set Transformer of the support), which
                               separates what the covariates add from what the architecture adds.
                               Its episodes are drawn again at every epoch from all the fitting categories, so
                               the cap of 3,000 episodes per size of the family does not apply to it (reviewer 3,
                               weakness 3), and a small grid of settings is tried.
  kernel family (cov_distance) the family with one weight per support row (teb.family_kernel), three parameters plus
                               the range and the floor of the weights, with the distance to the query taken in all the
                               covariates; the distances in the backbone's prediction and in an index covariate are
                               built by the caller.
  MixRule (train_mix)          the family with a heavy-tailed prior (reviewer 1, weakness 4 and question 5): the
                               Student-t prior written as a scale mixture of normals and discretized, so the posterior
                               mean stays in closed form: a mixture, over the scales, of the posterior means of the
                               family weighted by their marginal likelihoods. Not log-concave, so slopes above one
                               are possible (Proposition B.6(b) of the paper). Its shape p stays in [0, 1].
  train_by_size                one member of the family per support size on any backbone (reviewer 2, question 4).

Status: written on 3 Dec 2026; unit tests in tests/test_heads_cov.py (synthetic data). Never run on the real data
before the cluster jobs cluster/real_cov.slurm and cluster/lcurve.slurm.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .core import _pieces
from .family import LK_BOUNDS, LS_BOUNDS, loo_loss
from .family_one import DEFAULT_PATH, train_one


# ------------------------------------------------------------------------------------------- distances
def standardize(X, rows, clip=6.0):
    """Columns of X (without the intercept) centered and divided by their standard deviation over `rows`, clipped at
    `clip` standard deviations (a rare dummy would otherwise take a huge value); constant columns dropped."""
    Z = np.asarray(X, float)
    mu, sd = Z[rows].mean(axis=0), Z[rows].std(axis=0)
    keep = sd > 1e-12
    return np.clip((Z[:, keep] - mu[keep]) / sd[keep], -clip, clip)


def cov_distance(Z, S, q, chunk=20000):
    """(E, m) distances between the covariates of the support rows S (E, m) and of the query rows q (E,): root mean
    squared difference over the columns of Z (already standardized)."""
    S, q = np.asarray(S), np.asarray(q)
    out = np.empty(S.shape, float)
    for i in range(0, S.shape[0], chunk):
        d = Z[S[i:i + chunk]] - Z[q[i:i + chunk]][:, None, :]
        out[i:i + chunk] = np.sqrt(np.mean(d * d, axis=2))
    return out


# ------------------------------------------------------------------------------------------- set head
SET_GRID = (dict(d=64, lr=1e-3, weight_decay=1e-5), dict(d=64, lr=3e-3, weight_decay=1e-3),
            dict(d=128, lr=1e-3, weight_decay=1e-4), dict(d=32, lr=3e-3, weight_decay=1e-5))


def _set_net(p_x, d, heads, d_x, use_x):
    import torch
    from torch import nn

    class SetNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_x = use_x
            if use_x:
                self.proj = nn.Linear(p_x, d_x)
                self.tok = nn.Linear(2 * d_x + 1, d)
                self.qry = nn.Linear(d_x, d)
            else:
                self.tok = nn.Linear(1, d)
                self.seed = nn.Parameter(torch.zeros(1, 1, d))
            self.enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True)
            self.att = nn.MultiheadAttention(d, heads, batch_first=True)
            self.out = nn.Sequential(nn.Linear(2 * d + 1, d), nn.ReLU(), nn.Linear(d, 1))
            self.skip = nn.Parameter(torch.tensor(0.5))          # weight on the mean of the support, a warm start

        def forward(self, r, xs=None, x0=None):
            b, m = r.shape
            if self.use_x:
                zs, z0 = self.proj(xs), self.proj(x0)
                t = self.tok(torch.cat([zs, zs - z0[:, None, :], r[:, :, None]], dim=2))
                q = self.qry(z0)[:, None, :]
            else:
                t = self.tok(r[:, :, None])
                q = self.seed.expand(b, 1, -1)
            h = self.enc(t)
            a, _ = self.att(q, h, h, need_weights=False)
            feat = torch.cat([a[:, 0, :], h.mean(dim=1), torch.full((b, 1), 1.0 / m)], dim=1)
            return self.skip * r.mean(dim=1) + self.out(feat).squeeze(1)

    return SetNet()


class SetHead:
    """A trained set head. predict(S, q) takes row indices: supports (E, m) and queries (E,)."""

    def __init__(self, tau, scale, net, res, Z, use_x, criterion, epochs, setting, log, episodes):
        self.tau, self.scale, self.net, self.res, self.Z, self.use_x = float(tau), float(scale), net, res, Z, use_x
        self.criterion, self.epochs, self.setting, self.log, self.episodes = float(criterion), int(epochs), setting, log, episodes

    def predict(self, S, q, batch=4096):
        import torch
        S, q = np.asarray(S), np.asarray(q)
        out = np.empty(S.shape[0])
        self.net.eval()
        with torch.no_grad():
            for i in range(0, S.shape[0], batch):
                out[i:i + batch] = _forward(self.net, self.res, self.Z, S[i:i + batch], q[i:i + batch], self.scale,
                                            self.use_x).numpy()
        return self.scale * out

    def describe(self):
        return dict(scale=self.scale, criterion=self.criterion, epochs=self.epochs, setting=self.setting, grid=self.log,
                    use_x=bool(self.use_x), episodes_per_epoch=self.episodes)


def _forward(net, res, Z, S, q, scale, use_x):
    import torch
    r = torch.as_tensor(res[S] / scale, dtype=torch.float32)
    if not use_x:
        return net(r)
    return net(r, torch.as_tensor(Z[S], dtype=torch.float32), torch.as_tensor(Z[q], dtype=torch.float32))


def _train_set(res, qres, Z, tr_groups, va, tau, scale, sizes, rng, use_x, d, lr, weight_decay, epochs, patience, batch,
               heads, d_x, cap_per_epoch, fixed=None, time=None):
    import torch
    from .episodes import episode_index
    torch.manual_seed(int(rng.integers(0, 2 ** 31 - 1)))
    net = _set_net(Z.shape[1], d, heads, d_x, use_x)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    def pinball(pred, target):
        e = target - pred
        return torch.mean(torch.maximum(tau * e, (tau - 1.0) * e))

    def evaluate():
        net.eval()
        tot = []
        with torch.no_grad():
            for m, (S, q) in va.items():
                pr = torch.cat([_forward(net, res, Z, S[i:i + 4096], q[i:i + 4096], scale, use_x) for i in range(0, q.size, 4096)])
                tot.append(pinball(pr, torch.as_tensor(qres[q] / scale, dtype=torch.float32)).item())
        net.train()
        return float(np.mean(tot))

    best, state, bad, done, n_ep = np.inf, None, 0, 0, 0
    for epoch in range(epochs):
        # fresh subsets at every epoch, unless the episodes are given (a fixed budget: experiments/learning_curve.py)
        ep = fixed if fixed is not None else episode_index(tr_groups, rng, small_m=sizes, max_per_m=cap_per_epoch, time=time)
        n_ep = int(sum(q.size for _, q in ep.values()))
        batches = [(m, idx) for m, (S, q) in ep.items() for idx in np.array_split(rng.permutation(q.size), max(1, q.size // batch))]
        for j in rng.permutation(len(batches)):
            m, idx = batches[j]
            S, q = ep[m]
            opt.zero_grad()
            loss = pinball(_forward(net, res, Z, S[idx], q[idx], scale, use_x), torch.as_tensor(qres[q[idx]] / scale, dtype=torch.float32))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        done = epoch + 1
        score = evaluate()
        if score < best - 1e-6:
            best, bad = score, 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if state is not None:
        net.load_state_dict(state)
    net.eval()
    return net, best, done, n_ep


def train_set_head(res, Z, groups_rows, tau, scale, sizes, rng=None, use_x=True, qres=None, grid: Sequence[dict] = SET_GRID,
                   epochs=60, patience=8, batch=512, heads=4, d_x=16, cap_per_epoch: Optional[int] = None,
                   max_val: Optional[int] = 20000, fixed: Optional[dict] = None, time=None) -> SetHead:
    """res: per-row residuals of the backbone that summarize the support; qres: those that score the query (default:
    res). Z: (N, p) standardized covariates without the intercept. groups_rows: the rows of every fitting category.
    A fifth of the categories is held out to stop the training and to choose among the settings of `grid` (at most
    max_val of their episodes per size); the others give, at every epoch and for every size m of `sizes`, a fresh
    random subset of m + 1 rows and its m + 1 leave-one-out episodes (at most cap_per_epoch of them per size, drawn
    again at every epoch). With `fixed` (dict m -> (S, q) of row indices) the training episodes are those of `fixed`
    whose category is not held out, the same at every epoch. `time`: forecast episodes (teb.episodes).
    Raises ImportError without torch."""
    import torch
    from .episodes import episode_index
    rng = np.random.default_rng(0) if rng is None else rng
    torch.set_num_threads(1)
    scale = float(scale) if scale > 0 else 1.0
    res = np.asarray(res, float)
    qres = res if qres is None else np.asarray(qres, float)
    Z = np.asarray(Z, np.float32)
    groups = [np.asarray(r) for r in groups_rows if len(r) >= 2]
    held = rng.random(len(groups)) < 0.2
    tr = [g for g, h in zip(groups, held) if not h]
    va = episode_index([g for g, h in zip(groups, held) if h], rng, small_m=sizes, max_per_m=max_val, time=time)
    va = {m: v for m, v in va.items() if v[1].size >= 10}
    if not tr or not va:
        raise ValueError("train_set_head: too few categories")
    if fixed is not None:
        mine = np.zeros(res.size, bool)
        mine[np.concatenate(tr)] = True
        fixed = {int(m): (np.asarray(S)[mine[np.asarray(q)]], np.asarray(q)[mine[np.asarray(q)]]) for m, (S, q) in fixed.items()}
        fixed = {m: v for m, v in fixed.items() if v[1].size > 0}
        if not fixed:
            raise ValueError("train_set_head: no fixed episode outside the held-out categories")
    seed = int(rng.integers(0, 2 ** 31 - 1))
    best, log = None, []
    for setting in grid:
        net, crit, done, n_ep = _train_set(res, qres, Z, tr, va, float(tau), scale, tuple(sizes), np.random.default_rng(seed),
                                           use_x, epochs=epochs, patience=patience, batch=batch, heads=heads, d_x=d_x,
                                           cap_per_epoch=cap_per_epoch, fixed=fixed, time=time, **setting)
        log.append(dict(setting, criterion=crit * scale, epochs=done))
        if best is None or crit < best[1]:
            best = (net, crit, done, dict(setting), n_ep)
    return SetHead(tau, scale, best[0], res, Z, use_x, best[1] * scale, best[2], best[3], log, best[4])


# ------------------------------------------------------------------------------------------- heavy-tailed prior
MIX_EDGES = (0.0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97, 1.0)
MIX_P_BOUNDS = (0.0, 1.0)        # outside [0, 1] the working likelihood grows exponentially on one side, and a prior
#                                  with polynomial tails does not make the posterior integrable (the Gaussian one does)


def scale_mixture(nu=3.0, edges=MIX_EDGES):
    """(variance multipliers, weights) of a discretized Student-t prior with nu degrees of freedom: u | lam is
    N(0, s^2 / lam) with lam ~ Gamma(nu / 2, rate nu / 2); lam takes the quantile at the middle of each probability
    cell of `edges`, with the probability of the cell. The cells are finer in the lower tail of lam, which carries the
    heavy tail of u."""
    from scipy.stats import gamma
    e = np.asarray(edges, float)
    lam = gamma.ppf(0.5 * (e[:-1] + e[1:]), a=nu / 2.0, scale=2.0 / nu)
    return 1.0 / lam, np.diff(e)


def post_mean_mix(R, p, sigma, s2, mult, w, max_elems=2_000_000):
    """Posterior mean of the effect for a (B, m) matrix of residuals, working loss rho_p with scale sigma, and the prior
    sum_k w_k N(0, s2 mult_k). Exact: for each scale the posterior is that of the family, with marginal likelihood
    exp(lse_k) (teb.core._pieces: the normalizing constants of the prior cancel), so the mean is the average of the
    posterior means weighted by w_k exp(lse_k)."""
    Rs = np.sort(np.atleast_2d(np.asarray(R, float)), axis=1)
    B, m = Rs.shape
    if m == 0:
        return np.zeros(B)
    out = np.empty(B)
    step = max(1, max_elems // ((m + 1) * len(w)))
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(0, B, step):
            logs, means = [], []
            for a, wk in zip(mult, w):
                P = _pieces(Rs[i:i + step], p, sigma, s2 * a)
                means.append(np.sum(P["w"] * P["m_k"], axis=1))
                logs.append(P["lse"] + np.log(wk))
            L = np.stack(logs, axis=1)
            W = np.exp(L - logsumexp(L, axis=1, keepdims=True))
            out[i:i + step] = np.sum(W * np.stack(means, axis=1), axis=1)
    return out


def rule_mix(R, p, log_s, log_kappa, scale, mult, w):
    """Centered rule: the posterior mean at R minus the posterior mean at a support of zeros."""
    R = np.atleast_2d(np.asarray(R, float))
    s = float(np.exp(log_s)) * scale
    sigma = s / float(np.exp(log_kappa))
    return post_mean_mix(R, p, sigma, s * s, mult, w) - post_mean_mix(np.zeros((1, R.shape[1])), p, sigma, s * s, mult, w)[0]


class MixRule:
    """The family with a scale-mixture prior, one member for every support size and one trained offset per size."""

    def __init__(self, tau, scale, theta, nu, offsets, loss_by_m, criterion, criterion_start):
        self.tau, self.scale, self.theta, self.nu = float(tau), float(scale), tuple(float(t) for t in theta), float(nu)
        self.offsets, self.loss_by_m = offsets, loss_by_m
        self.criterion, self.criterion_start = float(criterion), float(criterion_start)
        self.mult, self.w = scale_mixture(nu)

    def summary(self, R):
        return rule_mix(R, self.theta[0], self.theta[1], self.theta[2], self.scale, self.mult, self.w)

    def offset(self, m):
        if not self.offsets:
            return 0.0
        return self.offsets[m] if m in self.offsets else self.offsets[min(self.offsets, key=lambda j: abs(j - m))]

    def predict(self, R, intercept=True):
        R = np.atleast_2d(np.asarray(R, float))
        return self.summary(R) + (self.offset(R.shape[1]) if intercept else 0.0)

    def describe(self):
        return dict(theta=list(self.theta), nu=self.nu, tau=self.tau, scale=self.scale, criterion=self.criterion,
                    criterion_start=self.criterion_start, offsets={int(m): float(v) for m, v in self.offsets.items()},
                    loss_by_m={int(m): float(v) for m, v in self.loss_by_m.items()})


def train_mix(ep, tau, scale, starts: Sequence[Sequence[float]], nu=3.0, max_ep=6000, rng=None, maxiter=160) -> MixRule:
    """Train (p, log s, log kappa) of the family with the discretized Student-t prior by the criterion of
    teb.family_one (mean over the sizes of the pinball loss with the best offset of each size).

    ep      dict m -> (S, q): (E, m) support residuals and (E,) query residuals
    starts  starting points (p, log s, log kappa), for instance the trained Gaussian member; the first one also gives
            criterion_start, the criterion of the mixture rule at the parameters of the Gaussian member
    The shape p stays in [0, 1] (see MIX_P_BOUNDS); a start outside is moved to [0.02, 0.98]."""
    rng = np.random.default_rng(0) if rng is None else rng
    scale = float(scale) if scale > 0 else 1.0
    mult, w = scale_mixture(nu)
    data = {}
    for m in sorted(ep):
        S, q = np.asarray(ep[m][0], float), np.asarray(ep[m][1], float)
        if q.size == 0:
            continue
        if q.size > max_ep:
            sel = rng.choice(q.size, max_ep, replace=False)
            S, q = S[sel], q[sel]
        data[int(m)] = (S, q)
    if not data:
        raise ValueError("no episodes")

    def parts(th):
        return {m: loo_loss(q - rule_mix(S, th[0], th[1], th[2], scale, mult, w), tau) for m, (S, q) in data.items()}

    def obj(th):
        if not (MIX_P_BOUNDS[0] <= th[0] <= MIX_P_BOUNDS[1] and LS_BOUNDS[0] <= th[1] <= LS_BOUNDS[1]
                and LK_BOUNDS[0] <= th[2] <= LK_BOUNDS[1]):
            return 1e9
        val = float(np.mean([v[0] for v in parts(th).values()]))
        return val if np.isfinite(val) else 1e9

    starts = [np.array([min(max(float(st[0]), 0.02), 0.98), float(st[1]), float(st[2])]) for st in starts]
    v0 = obj(starts[0])
    best = (v0, starts[0])
    for st in starts:
        simplex = np.vstack([st] + [st + step for step in np.diag([0.08 if st[0] < 0.9 else -0.08, 0.5, 0.5])])
        res = minimize(obj, st, method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=2e-3, fatol=1e-9, maxiter=maxiter))
        if res.fun < best[0]:
            best = (float(res.fun), np.array(res.x, float))
    pr = parts(best[1])
    return MixRule(tau, scale, best[1], nu, {m: v[1] for m, v in pr.items()}, {m: v[0] for m, v in pr.items()}, best[0], v0)


# ------------------------------------------------------------------------------------------- one member per size
class BySizeRule:
    """One trained member of the family per support size (HSS-size on any backbone)."""

    def __init__(self, rules: Dict[int, object]):
        self.rules = rules

    def predict(self, R):
        R = np.atleast_2d(np.asarray(R, float))
        m = R.shape[1]
        rule = self.rules[m] if m in self.rules else self.rules[min(self.rules, key=lambda j: abs(j - m))]
        return rule.predict(R)

    def describe(self):
        return {int(m): r.describe() for m, r in self.rules.items()}


def train_by_size(ep, tau, scale, path: str = DEFAULT_PATH, rng=None) -> BySizeRule:
    """teb.family_one.train_one separately on the episodes of each support size."""
    rules = {}
    for m in sorted(ep):
        if np.asarray(ep[m][1]).size >= 50:
            rules[int(m)] = train_one({m: ep[m]}, tau, scale, path=path, rng=rng)
    if not rules:
        raise ValueError("train_by_size: no support size has 50 episodes")
    return BySizeRule(rules)
