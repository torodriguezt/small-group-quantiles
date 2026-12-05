"""experiments/main_closed.py (5 Dec 2026) on synthetic data: the episodes it rebuilds are those of
experiments/pilot_backbone.py, and its ablation with the shape fixed at the level keeps p = tau.
Run with pytest, or `python tests/test_main_closed.py`."""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def synthetic(G=500, seed=0):
    rng = np.random.default_rng(seed)
    n = np.where(rng.random(G) < 0.3, 1, rng.integers(2, 15, G))
    gid = np.repeat(np.arange(G), n)
    x1 = rng.normal(size=gid.size)
    scale = np.exp(0.5 * rng.normal(size=G))
    y = x1 + rng.normal(size=G)[gid] + scale[gid] * rng.standard_t(5, size=gid.size)
    X = np.column_stack([np.ones(gid.size), x1])
    return y, X, gid


def test_rebuilt_episodes_are_those_of_the_pilot():
    import main_closed as MC
    import pilot_backbone as PB
    y, X, gid = synthetic()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "toy.npz")
        np.savez(path, y=y, X=X, gid=gid)
        cfg = dict(V=3, reps=2, sizes=[1, 2, 3, 5], cap=30, min_groups=20, backbones=["TQ"], iters=1, boxes=(),
                   tune=False, threads=1, max_groups=None, lqmm=False, stat=False, tuned_from=None, more=(), more_on=())
        _, arr = PB.run(path, "toy", 0.9, 4, cfg)
    from teb.episodes import group_rows
    labels, rows_all = group_rows(gid)
    _, folds = MC.rebuild(rows_all, 4, 3, 30, (1, 2, 3, 5), 2, None)
    m = np.concatenate([b[0] for _, _, blocks in folds for b in blocks])
    g = np.concatenate([labels[np.array(test)] for _, test, blocks in folds for _ in blocks])
    assert np.array_equal(m, arr["m"]) and np.array_equal(g, arr["g"])


def test_fixed_shape_keeps_the_level():
    import main_closed as MC
    from teb.family_one import train_one
    rng = np.random.default_rng(3)
    ep = {}
    for m in (1, 2, 3):
        u, s = rng.normal(size=1500), np.exp(0.6 * rng.normal(size=1500))
        ep[m] = (u[:, None] + s[:, None] * rng.normal(size=(1500, m)), u + s * rng.normal(size=1500))
    fixed = MC.train_fixed_shape(ep, 0.9, 1.0, rng=np.random.default_rng(0))
    free = train_one(ep, 0.9, 1.0, rng=np.random.default_rng(0))
    if fixed.kind == "posterior":
        assert fixed.shape(1) == fixed.shape(3) == 0.9
    assert free.criterion <= fixed.criterion * (1 + 1e-6) + 1e-9      # a free shape is never worse on its episodes


def test_modes_pair_with_the_ablations():
    """--modes (6 Dec 2026): on the residuals of one fold and the same stream, FAMR_GB and FAMPT_GB are those of the
    ablation run, and the rules of the mode are trained on the same episodes."""
    import main_closed as MC
    y, X, gid = synthetic(G=400, seed=5)
    rt = y - X @ np.array([0.0, 1.0])
    from teb.episodes import group_rows
    labels, rows_all = group_rows(gid)
    fit_groups = [r for j, r in enumerate(rows_all) if j % 4 != 0]
    sizes, tau = (1, 2, 3, 5), 0.9
    abl, _ = MC.fold_rules(rt, gid, fit_groups, tau, sizes, 30, np.random.default_rng([7, 0, 2029]), None)
    mod, desc = MC.mode_rules(rt, gid, fit_groups, tau, sizes, 30, np.random.default_rng([7, 0, 2029]), None)
    assert sorted(mod) == sorted(MC.METHODS_MODES)
    test = [r for j, r in enumerate(rows_all) if j % 4 == 0 and r.size >= 3]
    S = np.stack([r[:2] for r in test])
    for nm in ("FAMR_GB", "FAMPT_GB", "MODE_GB", "EB_GB"):
        assert np.array_equal(abl[nm](S), mod[nm](S)), nm
    assert desc["modefampt_gb"]["theta"][0] == tau
    # trained by (3) on its episodes, the family of modes is not worse there than the mode at the scales of marginal
    # likelihood with its best offsets (a member of the family of modes up to the centering)
    assert desc["modefam_gb"]["criterion"] <= desc["modefampt_gb"]["criterion"] * (1 + 1e-3)


if __name__ == "__main__":
    test_rebuilt_episodes_are_those_of_the_pilot()
    test_fixed_shape_keeps_the_level()
    test_modes_pair_with_the_ablations()
    print("ok")
