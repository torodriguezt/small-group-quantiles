import json
import sys
from collections import defaultdict

import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
cells = defaultdict(list)
for r in rows:
    cells[(r["design"], r["tau"])].append(r)
M = ("TEB", "BLUP", "ENC")
print(f"{len(rows)} runs. Excess pinball loss x100 (mean over reps); all three methods use the SAME cross-fitted size offsets")
print(f"{'design':12s} {'tau':>5s} {'reps':>4s} " + " ".join(f"{m:>7s}" for m in M) +
      "   TEB vs best other   wins(TEB<both)/reps | cal error " + " ".join(f"{m:>6s}" for m in M) + " | c(TEB)")
for (d, t), rr in sorted(cells.items()):
    ex = {m: np.mean([r[m]["excess"] for r in rr]) for m in M}
    cal = {m: np.mean([r[m]["cal"] for r in rr]) for m in M}
    best_other = min(ex["BLUP"], ex["ENC"])
    wins = sum(r["TEB"]["excess"] < min(r["BLUP"]["excess"], r["ENC"]["excess"]) for r in rr)
    c = np.mean([i["c"] for r in rr for i in r["TEB"]["info"]])
    print(f"{d:12s} {t:5.2f} {len(rr):4d} " + " ".join(f"{ex[m]:7.2f}" for m in M) +
          f"   {100 * (ex['TEB'] / best_other - 1):+8.0f}%          {wins}/{len(rr)}               | "
          + " ".join(f"{cal[m]:6.3f}" for m in M) + f" | {c:.2f}")
print()
print("Excess loss by training size (x100), TEB / BLUP / ENC")
for (d, t), rr in sorted(cells.items()):
    line = f"{d:12s} {t:5.2f} "
    for n in ("1", "2", "3", "5", "10", "30"):
        line += f" n={n}: " + "/".join(f"{np.mean([r[m]['ex_by'][n] for r in rr]):.2f}" for m in M)
    print(line)
print()
print("Coverage by training size (mean over reps), TEB-CF; share of test rows with an exact (Theorem 4.3) offset")
for (d, t), rr in sorted(cells.items()):
    line = f"{d:12s} {t:5.2f} "
    for n in ("1", "2", "3", "5", "10", "30"):
        v = [r["TEB"]["cov_by"][n] for r in rr]
        line += f" n={n}: {np.mean(v):.3f}"
    line += f" | exact share {np.mean([r['TEB']['share_exact'] for r in rr]):.2f}"
    print(line)
print()
print("Same, BLUP-CF")
for (d, t), rr in sorted(cells.items()):
    line = f"{d:12s} {t:5.2f} "
    for n in ("1", "2", "3", "5", "10", "30"):
        v = [r["BLUP"]["cov_by"][n] for r in rr]
        line += f" n={n}: {np.mean(v):.3f}"
    print(line)
