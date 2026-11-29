"""Final table of the real-data m-shot benchmark (real_final.py outputs).
Pinball loss relative to the pooled predictor (%), every method with size-conformal offsets.
Usage: python tabla_final.py <dir with *.json> [--md]"""
import glob
import json
import os
import sys

d = sys.argv[1]
md = "--md" in sys.argv
cols = ["OS", "MODE", "TEB", "BLUP", "2STEP", "gTEB", "gTEB3", "AGG", "SEL"]
tot = {c: [] for c in cols}
within1 = {c: 0 for c in cols}
ncell = 0
for tag in ("airbnb", "vehicles", "rossmann"):
    for tau in ("0.05", "0.5", "0.95"):
        f = f"{d}/{tag}_{tau}.json"
        if not os.path.exists(f):
            continue
        F = json.load(open(f))
        print(f"\n[{F['name']}] tau={tau}" + ("" if md else "   (z: SEL against the best of BLUP and 2STEP is in the last column)"))
        if md:
            print("| m | grupos | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 2))
        else:
            print(f"{'m':>3s} {'groups':>6s} " + " ".join(f"{c:>7s}" for c in cols) + "   z(BLUP) z(2STEP) z(TEB)")
        for m, r in F["by_m"].items():
            base = r["loss"]["pooled"]
            v = {c: 100 * (r["loss"][c] / base - 1) for c in cols}
            best = min(v.values())
            if r["groups"] >= 200:
                ncell += 1
                for c in cols:
                    tot[c].append(v[c])
                    within1[c] += v[c] <= best + 1.0
            if md:
                print(f"| {m} | {r['groups']} | " + " | ".join((f"**{v[c]:+.1f}**" if v[c] <= best + 1e-9 else f"{v[c]:+.1f}") for c in cols) + " |")
            else:
                z = r["z_vs_SEL"]
                print(f"{m:>3s} {r['groups']:6d} " + " ".join(f"{v[c]:+7.1f}" for c in cols)
                      + f"   {z['BLUP']:+6.1f} {z['2STEP']:+7.1f} {z['TEB']:+6.1f}")
print(f"\nSummary over the {ncell} cells with at least 200 groups: mean relative loss, and number of cells within 1 point of the best")
for c in cols:
    if tot[c]:
        print(f"  {c:6s} mean {sum(tot[c]) / len(tot[c]):+6.1f}%   within 1 point of the best in {within1[c]:2d}/{ncell}")
