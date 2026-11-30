"""Tables of the runs of v0.6: experiments/aggregate.py with a method of v0.6 as the reference.

  python experiments/aggregate_v06.py [--ref FAMK]
        reads results/real_v06, results/blackbox_v06, results/sim_v06/sim.jsonl
        and writes results/tables_v06 (cells.json and the Markdown tables)

--ref is the proposed method, the one the checkpoint judges (default FAM1, one rule for all sizes on a linear
backbone). After the revision of 30 Nov 2026 the candidates are
    FAM1_BB   the family on the backbone with the smallest training criterion (linear, trees or MLP)
    FAMK      the same with one temperature per support row (kernel heads), when the run used --kernel
In cells.json the comparisons "vs_fam" are then against that method. Its variants and components (the FAM of v0.5,
the single-backbone and three-parameter families, the heads on each backbone and the kernel heads) do not count as
competitors when the best method of a cell is determined; they are reported as ablations. The backbones alone
(TREE, TREEQ, MLP0: a regressor without the group) do count.

Status: NOT executed on real results with the methods added on 30 Nov 2026 (it wraps experiments/aggregate.py).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

import aggregate  # noqa: E402

OURS = ["FAM_A", "FAM_B", "FAM", "FAM1_A", "FAM1_B", "FAM1_P", "FAM1_C", "FAM1", "MEAN_T", "FAM1_T", "MEAN_TQ", "FAM1_TQ",
        "MEAN_N", "FAM1_N", "FAM1_BB", "FAMK_F", "FAMK_Z", "FAMK"]

if __name__ == "__main__":
    ref = "FAM1"
    if "--ref" in sys.argv:
        i = sys.argv.index("--ref")
        ref = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    if ref not in OURS:
        raise SystemExit(f"--ref {ref}: use one of {OURS}")
    aggregate.FAM = ref
    aggregate.HIDE = tuple(m for m in OURS if m != ref)
    aggregate.ORDER = ["OS", "MODE_EB", "MODE", "EB", "TEB", "BLUP", "2STEP", "AURORA", "AURORA_KNN", "STACK", "GBM_OS",
                       "TRULE", "LQMM", "TREE", "TREEQ", "MLP0"] + [m for m in OURS if m != ref] + [ref]
    for flag, default in (("--real", "results/real_v06"), ("--blackbox", "results/blackbox_v06"),
                          ("--sim", "results/sim_v06/sim.jsonl"), ("--out", "results/tables_v06")):
        if flag not in sys.argv:
            sys.argv += [flag, default]
    aggregate.main()
