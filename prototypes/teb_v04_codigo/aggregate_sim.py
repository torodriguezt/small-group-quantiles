"""Summarize bench_sim results: mean excess pinball loss (x100) and size-conditional calibration error,
and excess loss relative to TEB."""
import glob
import json
import sys

import numpy as np

COLS = ["pooled", "mode", "mode+shift", "mode+mondrian", "mode-LOO", "enc+shift", "enc+mondrian",
        "lmm-q", "lmm-q+mondrian", "EB+delta", "c*-HW", "SafeBayes", "TEB", "TEB+size-delta"]

rows = []
for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "results/bench_*.json")):
    rows += json.load(open(f))
cells = {}
for r in rows:
    cells.setdefault((r["design"], r["tau"]), []).append(r)

def fmt_table(metric_idx, title, rel=False):
    print(f"\n{title}")
    print(f"{'design':12s} {'tau':>5s} {'reps':>4s} " + " ".join(f"{c:>9.9s}" for c in COLS))
    for (d, t), rr in sorted(cells.items()):
        vals = {c: np.mean([x["out"][c][metric_idx] for x in rr]) for c in COLS}
        if rel:
            base = vals["TEB"]
            line = " ".join(f"{100 * (vals[c] / base - 1):+9.0f}" for c in COLS)
        else:
            line = " ".join(f"{vals[c]:9.2f}" if metric_idx == 0 else f"{vals[c]:9.3f}" for c in COLS)
        print(f"{d:12s} {t:5.2f} {len(rr):4d} " + line)

fmt_table(0, "Excess pinball loss x100 (mean over replicates)")
fmt_table(0, "Excess loss relative to TEB (%; positive = worse than TEB)", rel=True)
fmt_table(1, "Size-conditional calibration error  sum_n P(n)|cov_n - tau|")

print("\nSelected factors (mean over replicates): TEB c | c*-HW | SafeBayes | mode-LOO c")
for (d, t), rr in sorted(cells.items()):
    m = lambda k: np.mean([x["info"][k] for x in rr])
    print(f"{d:12s} {t:5.2f}  {m('c_teb'):6.2f} {m('c_hw'):6.2f} {m('c_sb'):6.2f} {m('c_mode'):7.2f}")

# head-to-head summaries
def wins(a, b):
    w = sum(np.mean([x["out"][a][0] for x in rr]) < np.mean([x["out"][b][0] for x in rr]) for rr in cells.values())
    return w, len(cells)
print("\nHead-to-head (cells where first beats second, by mean excess loss):")
for a, b in [("TEB", "mode+mondrian"), ("TEB+size-delta", "mode+mondrian"), ("TEB", "mode-LOO"),
             ("TEB", "c*-HW"), ("TEB", "SafeBayes"), ("TEB", "enc+mondrian"), ("TEB", "lmm-q+mondrian"),
             ("TEB+size-delta", "TEB")]:
    w, n = wins(a, b)
    print(f"  {a:15s} vs {b:15s}: {w}/{n}")
