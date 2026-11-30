"""Black-box competitors against the methods of v0.6 on the same episodes.

Same options and output format as experiments/run_blackbox.py. The closed-form methods scored on the episodes of
the refits are those of v0.5 plus FAM1 (one rule for all sizes) and, for every group-free backbone that is fitted
(teb.backbones), the backbone alone and the shrunken mean and the family as heads on it:

    T    TREE,  MEAN_T,  FAM1_T      LightGBM regression without the group
    TQ   TREEQ, MEAN_TQ, FAM1_TQ     LightGBM at level tau without the group
    N    MLP0,  MEAN_N,  FAM1_N      the body of the embedding network without the embedding
    FAM1_BB                          the family on the backbone with the smallest training criterion

Extra options (the rest are those of run_blackbox.py):
  --backbones T TQ N     group-free backbones to fit (default: T)
  --kernel F Z           kernel heads on the chosen backbone (FAMK_F, FAMK_Z, FAMK): support rows near the query
                         count more; the distance is in the backbone's prediction (F) or in an index covariate (Z)
  --index NAME           the index covariate of Z, by its name in the data file (for a panel, the time)
  --only NAME [NAME...]  keep only these black-box models, by their name in the tables (for instance Emb-MLP)

Output: results/blackbox_v06 unless --out is given.

  python experiments/run_blackbox_v06.py --data data/vehicles.npz --backbones T TQ N --models nn --only Emb-MLP --tune

Status: executed on 30 Nov 2026 (five datasets, seed 0) to compare the embedding network with the family on a
backbone of the same capacity.
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

os.environ.setdefault("TEB_V06_RULES", "0")     # the t rule and the boosting rule are not needed here
os.environ.setdefault("TEB_V06_ABLATE", "0")

import run_blackbox  # noqa: E402
from teb.pipeline_v06 import fit_fold_v06  # noqa: E402

run_blackbox.fit_fold = fit_fold_v06            # at import time, so that worker processes use it as well
run_blackbox.CLOSED = ("pooled", "BLUP", "2STEP", "TEB", "FAM", "FAM1", "TREE", "MEAN_T", "FAM1_T", "TREEQ", "MEAN_TQ",
                       "FAM1_TQ", "MLP0", "MEAN_N", "FAM1_N", "FAM1_BB", "FAMK_F", "FAMK_Z", "FAMK")

_MODELS, _MAKERS = run_blackbox.bb.default_models, run_blackbox.makers


def _keep_only(names):
    """Restrict the black-box models (and their tuning) to those whose name in the tables is in `names`."""
    run_blackbox.bb.default_models = lambda *a, **k: [m for m in _MODELS(*a, **k) if m.name in names]
    run_blackbox.makers = lambda *a, **k: {n: f for n, f in _MAKERS(*a, **k).items() if n in names}


if os.environ.get("TEB_V06_BB_ONLY"):           # set by --only; read here so that worker processes filter too
    _keep_only(os.environ["TEB_V06_BB_ONLY"].split(","))



def _kernel_options(a, rest):
    """--kernel F Z and --index NAME -> the environment variables read by teb.pipeline_v06."""
    if a.kernel:
        os.environ["TEB_V06_KERNEL"] = ",".join(k.upper() for k in a.kernel)
    if a.index:
        import numpy as np
        cols = [str(c) for c in np.load(rest[rest.index("--data") + 1], allow_pickle=False)["cols"]]
        if a.index not in cols:
            raise SystemExit(f"--index {a.index}: not a covariate of the data file. Covariates: {cols}")
        os.environ["TEB_V06_INDEX_COL"] = str(1 + cols.index(a.index))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--backbones", nargs="+", choices=("T", "TQ", "N"))
    ap.add_argument("--kernel", nargs="+", choices=("F", "Z", "f", "z"))
    ap.add_argument("--index")
    ap.add_argument("--only", nargs="+")
    a, rest = ap.parse_known_args()
    _kernel_options(a, rest)
    if a.backbones:
        os.environ["TEB_V06_BACKBONES"] = ",".join(a.backbones)
    if a.only:
        os.environ["TEB_V06_BB_ONLY"] = ",".join(a.only)
        _keep_only(a.only)
    if "--out" not in rest:
        rest += ["--out", "results/blackbox_v06"]
    sys.argv = [sys.argv[0]] + rest
    run_blackbox.main()
