"""Checks of episodes, conformal offsets, the simulation designs and one small end-to-end run of each harness."""
import numpy as np

from designs import DESIGNS, err_quantile, simulate
from teb.episodes import episode_index, fold_setup, group_rows, loo_index
from teb.mshot import run_mshot, run_static
from teb.stats import conformal_offset, split_adjust


def test_loo_index():
    sub = np.arange(12).reshape(3, 4)
    S, q = loo_index(sub)
    assert S.shape == (12, 3) and q.shape == (12,)
    for s, x in zip(S, q):
        assert x not in s and (x // 4) == (s[0] // 4)                # query left out, same group
    assert sorted(q.tolist()) == list(range(12))


def test_episode_index():
    rng = np.random.default_rng(0)
    gid = np.repeat(np.arange(50), rng.integers(1, 9, 50))
    _, rows = group_rows(gid)
    ep = episode_index(rows, rng, small_m=(1, 2, 3), loo_other=True, cap=30)
    for m, (S, q) in ep.items():
        assert S.shape == (q.size, m)
        assert np.all(gid[S] == gid[q][:, None])                     # support and query in the same group
        assert np.all(S != q[:, None])                               # the query is never in its support
    assert {1, 2, 3} <= set(ep)
    ep2 = episode_index(rows, np.random.default_rng(0), small_m=(1, 2, 3), loo_other=False, max_per_m=20)
    assert all(q.size <= 20 for _, q in ep2.values()) and set(ep2) == {1, 2, 3}


def test_fold_setup_is_deterministic():
    _, rows = group_rows(np.repeat(np.arange(40), 7))
    f1, c1 = fold_setup(rows, seed=3, V=4, cap=5)
    f2, c2 = fold_setup(rows, seed=3, V=4, cap=5)
    assert np.array_equal(f1, f2) and all(np.array_equal(a, b) for a, b in zip(c1, c2))
    assert all(r.size == 5 for r in c1) and set(f1.tolist()) == {0, 1, 2, 3}


def test_conformal_offset_and_split():
    assert conformal_offset(np.arange(1, 100), 0.95) == 95                 # ceil(0.95 * 100) = 95-th smallest
    assert conformal_offset([1.0, 2.0], 0.95) == np.inf
    assert conformal_offset([1.0, 2.0], 0.95, finite=True) == 2.0
    rng = np.random.default_rng(1)
    cov = []
    for _ in range(300):
        s = rng.standard_t(3, 400)
        adj = split_adjust(s, rng.permutation(400) % 2, 0.9)
        cov.append(np.mean(adj <= 0))
    assert 0.895 < np.mean(cov) < 0.915                                    # tau <= coverage <= tau + 1/(K+1)


def test_designs_true_quantile():
    for design in DESIGNS:
        d = simulate(design, 0.9, G=600, seed=11)
        assert d["y"].shape == d["q"].shape == d["gid"].shape
        assert abs(np.mean(d["y"] <= d["q"]) - 0.9) < 0.015                # q is the conditional 0.9-quantile
        assert np.isfinite(err_quantile(design, 0.05))


def test_static_harness_small():
    d = simulate("normal", 0.9, G=400, ntest=5, seed=5)
    train, test = np.where(~d["is_test"])[0], np.where(d["is_test"])[0]
    res = run_static(d["y"], d["X"], d["gid"], train, test, 0.9, seed=5, qtrue=d["q"], V=2, min_cal=30)
    for nm in ("pooled", "BLUP", "2STEP", "TEB", "FAM"):
        r = res["methods"][nm]
        assert np.isfinite(r["loss"]) and 0.8 < r["cov"] < 0.98
    assert res["methods"]["FAM"]["loss"] < res["methods"]["pooled"]["loss"]    # the group information helps
    assert res["methods"]["BLUP"]["loss"] < res["methods"]["pooled"]["loss"]


def test_mshot_harness_small():
    rng = np.random.default_rng(6)
    G = 500
    n = rng.integers(2, 9, G)
    gid = np.repeat(np.arange(G), n)
    x = rng.uniform(0, 2, gid.size)
    y = 1 + 2 * x + rng.normal(0, 1, G)[gid] + rng.normal(0, 1, gid.size)
    X = np.column_stack([np.ones(gid.size), x])
    summary, arrays = run_mshot(y, X, gid, 0.9, seed=0, V=2, reps=2, sizes=(1, 2), min_groups=20, verbose=False)
    assert set(summary["by_m"]) == {1, 2}
    k = summary["methods"].index("FAM")
    for m in (1, 2):
        cell = summary["by_m"][m]
        assert abs(cell["cov"]["FAM"] - 0.9) < 0.05                       # coverage after the size offset
        assert cell["loss"]["FAM"] < cell["loss"]["pooled"]
        assert arrays[f"L_{m}"].shape == (cell["groups"], len(summary["methods"]))
        assert np.all(np.isfinite(arrays[f"L_{m}"][:, k]))
