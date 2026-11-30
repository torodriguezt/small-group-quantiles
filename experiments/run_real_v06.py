"""m-shot benchmark with the methods of v0.6 added to those of v0.5 (see teb/pipeline_v06.py).

Same options, protocol, folds, episodes and output format as experiments/run_real.py; the result files contain
the scorers of v0.5 plus FAM1_A, FAM1_B, FAM1, TRULE, GBM_OS, TREE, MEAN_T and FAM1_T. Extra options:

  --path {p,c,pc}   how the shape of the rule depends on the support size (default: teb.family_one.DEFAULT_PATH)
  --no-tree         skip the tree backbone
  --no-rules        skip the t rule and the gradient-boosting rule
  --backbones T TQ N   group-free backbones (teb.backbones); default T
  --kernel F Z      kernel heads on the chosen backbone (FAMK_F, FAMK_Z, FAMK); see teb/family_kernel.py
  --index NAME      index covariate of the Z kernel, by its name in the data file (for a panel, the time)

  python experiments/run_real_v06.py --data data/airbnb.npz --workers 8          (writes to results/real_v06)
  python experiments/run_real_v06.py --data data/wages.npz --smoke

The methods of v0.5 are fitted again here (the two families of methods must be scored on the same episodes), so
this replaces a run of run_real.py; it does not need its output.
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

import run_real  # noqa: E402  (sets the thread variables and the import path)
import teb.mshot  # noqa: E402
from teb.pipeline_v06 import fit_fold_v06  # noqa: E402

teb.mshot.fit_fold = fit_fold_v06          # at import time, so that worker processes use it as well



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
    ap.add_argument("--path", choices=("p", "c", "pc"))
    ap.add_argument("--no-tree", action="store_true")
    ap.add_argument("--no-rules", action="store_true")
    ap.add_argument("--backbones", nargs="+", choices=("T", "TQ", "N"))
    ap.add_argument("--kernel", nargs="+", choices=("F", "Z", "f", "z"))
    ap.add_argument("--index")
    a, rest = ap.parse_known_args()
    _kernel_options(a, rest)
    if a.backbones:
        os.environ["TEB_V06_BACKBONES"] = ",".join(a.backbones)
    if a.path:
        os.environ["TEB_V06_PATH"] = a.path
    if a.no_tree:
        os.environ["TEB_V06_TREE"] = "0"
    if a.no_rules:
        os.environ["TEB_V06_RULES"] = "0"
    if "--out" not in rest:
        rest += ["--out", "results/real_v06"]
    sys.argv = [sys.argv[0]] + rest
    run_real.main()
