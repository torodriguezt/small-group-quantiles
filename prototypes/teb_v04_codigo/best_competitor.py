"""Numbers for the abstract: TEB against the strongest competitor in each dataset-level cell.

Input: long CSV with columns dataset, tau, split, method, loss (mean test pinball loss of the split).
Usage: python best_competitor.py results.csv --teb TEB --exclude EB EB+delta Mode Mean
For each cell, the best competitor is the method (other than TEB and the excluded ablations) with the
lowest mean loss over splits; the comparison is the mean over splits of loss_TEB/loss_best - 1, as in the
paper, with the across-split standard error (stability only: splits overlap).
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--teb", default="TEB")
ap.add_argument("--exclude", nargs="*", default=[])
a = ap.parse_args()

df = pd.read_csv(a.csv)
out = []
for (d, t), cell in df.groupby(["dataset", "tau"]):
    wide = cell.pivot(index="split", columns="method", values="loss")
    comp = [m for m in wide.columns if m != a.teb and m not in a.exclude]
    best = wide[comp].mean().idxmin()
    ratio = wide[a.teb] / wide[best] - 1
    out.append(dict(dataset=d, tau=t, best_competitor=best, teb=wide[a.teb].mean(), best=wide[best].mean(),
                    rel_pct=100 * ratio.mean(), se_pct=100 * ratio.std(ddof=1) / np.sqrt(len(ratio))))
res = pd.DataFrame(out)
print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
print("\nRange of (TEB / best - 1) in %:", res.rel_pct.min().round(1), "to", res.rel_pct.max().round(1))
