"""Checks of the simulation by number of training groups (experiments/run_sim_G.py, 5 Dec 2026): the refits in
batches reduce to run_sim_heads.score_refit with one batch and change nothing for a model that only looks at the group,
the training sets are nested and the test rows do not depend on G, a head that cannot be trained is recorded without
stopping the others, and a record has the format of the simulation."""
import numpy as np

import run_sim_G as G
import run_sim_heads as H
from designs import simulate

TAU = 0.9


def small(design="group_scale", n_train=200, n_cal=150, n_test=100, seed=13):
    d = simulate(design, TAU, G=n_train + n_cal + n_test, ntest=5, seed=seed)
    P = G.plan(d["gid"], d["is_test"], seed, n_train, n_cal, min_cal=30)
    return d, P


def small_dset():
    """Deep Sets with one setting and 20 epochs, for speed; returns the function to put back."""
    import teb.heads_extra as hx
    full = hx.train_deepset_tuned
    hx.train_deepset_tuned = lambda *a, **k: full(*a, **{**k, "grid": hx.DEEPSET_GRID[:1], "epochs": 20})
    return full


class GroupMean:
    """A 'model' that predicts the mean of the training responses of the group (0 for a group it has not seen)."""

    def fit(self, X, y, g):
        lab, inv = np.unique(np.asarray(g), return_inverse=True)
        self.mean = dict(zip(lab.tolist(), (np.bincount(inv, weights=y) / np.bincount(inv)).tolist()))
        return self

    def predict(self, X, g):
        return np.array([self.mean.get(k, 0.0) for k in np.asarray(g).tolist()])


class GlobalMean:
    """A 'model' that predicts the mean of all its training responses: it sees every group of the refit."""

    def fit(self, X, y, g):
        self.mean = float(np.mean(y))
        return self

    def predict(self, X, g):
        return np.full(len(np.asarray(g)), self.mean)


def test_plan_separates_training_calibration_and_test():
    d, P = small()
    f = P["folds"][0]
    assert P["n_cal"] == 150 and P["n_test"] == 100 and len(f["fit_groups"]) == 200
    test_groups = set(np.unique(d["gid"][P["test_rows"]]).tolist())
    assert test_groups == set(range(350, 450)) and set(f["fold_groups"]) == test_groups
    assert np.all(d["is_test"][P["test_rows"]])
    cal_rows = np.concatenate([idx.ravel() for idx in f["cal"].values()])
    assert set(np.unique(d["gid"][cal_rows]).tolist()) <= set(range(200, 350)) and not d["is_test"][cal_rows].any()
    fit_rows = np.concatenate(f["fit_groups"])
    assert d["gid"][fit_rows].max() < 200 and not d["is_test"][fit_rows].any()
    pooled = [r for lst in f["by_n"].values() for r in lst]
    assert all(200 <= d["gid"][r[0]] < 350 for r in pooled)
    for m, (ti, Sg, inv) in f["tests"].items():                 # the support of a test row: its group's training set
        assert Sg.shape[1] == m and np.all(d["gid"][Sg[inv, 0]] == d["gid"][P["test_rows"][ti]])


def test_one_batch_is_score_refit_and_batches_only_hide_other_groups():
    d, P = small(seed=7)
    f = dict(P["folds"][0], fit_groups=P["folds"][0]["fit_groups"][:50])
    args = (d["y"], d["X"], d["gid"])
    for model in (GroupMean, GlobalMean):
        ref, one, many = {}, {}, {}
        H.score_refit("M", lambda **kw: model(), {}, *args, P, f, P["test_rows"], TAU, ref)
        G.score_refit_batched("M", lambda **kw: model(), {}, *args, P["rows_of"], f, P["test_rows"], TAU, one, 10 ** 6)
        log = G.score_refit_batched("M", lambda **kw: model(), {}, *args, P["rows_of"], f, P["test_rows"], TAU, many, 13)
        assert np.isfinite(ref["M"]).all() and np.array_equal(ref["M"], one["M"])
        assert log["batch"] == 13 and log["refits"] > 30
        if model is GroupMean:                     # its prediction for a group uses that group only
            assert np.allclose(many["M"], ref["M"], atol=1e-12)
        else:
            assert not np.allclose(many["M"], ref["M"])
    assert G.batch_of(25) == 7 and G.batch_of(2000) == 500 and G.batch_of(1) == 1


def test_training_sets_are_nested_and_test_rows_fixed():
    import teb.heads_extra as hx
    full = small_dset()
    try:
        d, P = small()
        res = {g: G.evaluate(d["y"], d["X"], d["gid"], TAU, 13, d["q"], P, g, heads=("FAM1",), models=("GPB-lin",))
               for g in (40, 120)}
    finally:
        hx.train_deepset_tuned = full
    for g, r in res.items():
        assert r["log"]["n_fit_groups"] == g and r["log"]["batch"] == G.batch_of(g), r["log"]
        assert not r["failed"], r["errors"]
        assert r["log"]["models"]["GPB-lin"]["batch"] == G.batch_of(g)
    a, b = res[40]["methods"], res[120]["methods"]
    assert set(a) == set(b) == set(G.names(("FAM1",), ("GPB-lin",)))
    for nm in a:                                                  # the same test rows at every G
        assert a[nm]["n_test"] == b[nm]["n_test"] == P["test_rows"].size and a[nm]["cov_by"].keys() == b[nm]["cov_by"].keys()
    fg = P["folds"][0]["fit_groups"]
    assert all(x is y for x, y in zip(fg[:40], fg[:120]))         # the first 40 groups are among the first 120


def test_a_head_that_fails_is_recorded_and_the_others_go_on():
    import teb.heads_extra as hx
    full = hx.train_deepset_tuned

    def broken(*a, **k):
        raise ValueError("train_deepset: no support size has enough episodes")

    hx.train_deepset_tuned = G.guarded("DSET", broken, G.Failed)
    try:
        d, P = small("normal", seed=3)
        r = G.evaluate(d["y"], d["X"], d["gid"], TAU, 3, d["q"], P, 60, heads=("DSET", "FAM1"), models=())
    finally:
        hx.train_deepset_tuned = full
    assert r["failed"] == {"DSET_GB": [0]}, r["failed"]
    assert "enough episodes" in r["errors"]["DSET"][0][1] and r["log"]["dset"].get("error")
    assert np.isnan(r["methods"]["DSET_GB"]["loss"])
    for nm in ("FAM1_GB", "pooled", "BLUP", "2STEP", "GBFIX"):
        assert np.isfinite(r["methods"][nm]["loss"]) and nm not in r["failed"]


def test_optional_methods_run():
    import teb.heads_extra as hx
    full = small_dset()
    try:
        d, P = small("t3", seed=5)
        make = G.makers(TAU, 5)
        make["Emb-MLP"] = (lambda mk: (lambda **kw: mk(**{**kw, "epochs": 3})))(make["Emb-MLP"])
        r = G.evaluate(d["y"], d["X"], d["gid"], TAU, 5, d["q"], P, 100, heads=("FAM1",),
                       models=("LightGBM", "Emb-MLP"), lqmm=True, make=make)
    finally:
        hx.train_deepset_tuned = full
    assert set(r["methods"]) == set(G.names(("FAM1",), ("LightGBM", "Emb-MLP"), True))
    assert not r["failed"], r["errors"]
    assert {"LightGBM", "Emb-MLP"} <= set(r["log"]["tuned"])
    for nm in ("LightGBM", "Emb-MLP", "LQMM"):
        assert np.isfinite(r["methods"][nm]["loss"]) and 0.7 < r["methods"][nm]["cov"] < 0.99, (nm, r["methods"][nm])


def test_one_writes_a_record_with_its_size():
    import json
    import run_sim
    import teb.heads_extra as hx
    full = small_dset()
    try:
        cfg = dict(n_train=200, n_cal=150, n_test=100, min_cal=30, heads=["AURORA", "DSET", "NPMLE", "FAM1"],
                   models=["GPB-lin"], lqmm=False)
        r = G.one(("t3", 0.5, 2, 25, cfg))
    finally:
        hx.train_deepset_tuned = full
    assert "error" not in r, r.get("trace")
    assert r["seed"] == run_sim.seed_of("t3", 0.5, 2) and r["G"] == 200 and r["Gtr"] == 25 and r["backbone"] == "GB"
    assert set(r["methods"]) == set(G.names()) and r["log"]["n_fit_groups"] == 25
    for nm, m in r["methods"].items():
        assert {"excess", "cov", "cal_error", "cov_by", "excess_by", "n_test"} <= set(m)
        assert nm in r["failed"] or np.isfinite(m["excess"]), (nm, r["failed"])
    back = json.loads(json.dumps(r, default=float))                 # NaN of a failed head survives the round trip
    assert back["Gtr"] == 25 and set(back["methods"]) == set(r["methods"])
    import os
    import tempfile
    path = os.path.join(tempfile.mkdtemp(), "x.jsonl")
    with open(path, "w") as fh:
        fh.write(json.dumps(r, default=float) + "\n")
    assert G.done_keys([path], cfg) == {("t3", 0.5, 2, 25)}
    assert G.done_keys([path], dict(cfg, models=["GPB-lin", "LightGBM"])) == set()


def test_closed_heads_pair_with_the_default_run():
    """--heads TRULE MEAN FAMPT FAM1 (6 Dec 2026): the same data, backbone and episodes as the default run, so its HSS
    and its controls are those of the default run (here with NPMLE before HSS, which draws from the same stream)."""
    d, P = small("skewed_het", seed=7)
    ref = G.evaluate(d["y"], d["X"], d["gid"], TAU, 7, d["q"], P, 100, heads=("NPMLE", "FAM1"), models=())
    add = G.evaluate(d["y"], d["X"], d["gid"], TAU, 7, d["q"], P, 100, heads=("TRULE", "MEAN", "FAMPT", "FAM1"),
                     models=())
    assert set(add["methods"]) == set(G.names(("TRULE", "MEAN", "FAMPT", "FAM1"), ()))
    assert not add["failed"], add["errors"]
    for nm in ("pooled", "BLUP", "2STEP", "GBFIX", "FAM1_GB"):
        a, b = ref["methods"][nm], add["methods"][nm]
        assert a["loss"] == b["loss"] and a["cov"] == b["cov"], nm
    for nm in ("TRULE_GB", "MEAN_GB", "FAMPT_GB"):
        m = add["methods"][nm]
        assert np.isfinite(m["loss"]) and 0.7 < m["cov"] < 0.99, (nm, m)
