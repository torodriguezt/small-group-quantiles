"""Simulation with the methods of v0.6 added to those of v0.5 (see teb/pipeline_v06.py).

Same options and output format as experiments/run_sim.py, plus --path {p,c,pc}, --no-tree and --no-rules. In the
simulation the covariate effect is linear, so the tree backbone is skipped unless --tree is given.

  python experiments/run_sim_v06.py --out results/sim_v06/sim.jsonl --workers 16
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

import run_sim  # noqa: E402
import teb.mshot  # noqa: E402
from teb.pipeline_v06 import fit_fold_v06  # noqa: E402



def fit_fold_sim(y, X, gid, fit_groups, tau, sizes, rng, **kw):
    """The methods of v0.6 plus the lqmm-type predictor (teb.rules_extra.blp_ald), which costs nothing here."""
    from teb.rules_extra import add_lqmm
    scorers, info = fit_fold_v06(y, X, gid, fit_groups, tau, sizes, rng, **kw)
    return add_lqmm(scorers, info, tau), info


teb.mshot.fit_fold = fit_fold_sim
os.environ.setdefault("TEB_V06_TREE", "0")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--path", choices=("p", "c", "pc"))
    ap.add_argument("--tree", action="store_true")
    ap.add_argument("--no-rules", action="store_true")
    a, rest = ap.parse_known_args()
    if a.path:
        os.environ["TEB_V06_PATH"] = a.path
    if a.tree:
        os.environ["TEB_V06_TREE"] = "1"
    if a.no_rules:
        os.environ["TEB_V06_RULES"] = "0"
    if "--out" not in rest:
        rest += ["--out", "results/sim_v06/sim.jsonl"]
    sys.argv = [sys.argv[0]] + rest
    run_sim.main()
