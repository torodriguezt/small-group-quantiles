"""What the manuscript needs from the per-episode and per-fold files, in one small JSON, so that those files do
not have to be moved: docs/tablas_paper_extra.json. It complements experiments/export_csv.py.

  python experiments/export_extra.py [--blackbox results/blackbox_v06] [--real results/real_v06] [--data data]
                                     [--ref FAM1_BB] [--out docs/tablas_paper_extra.json]

Contents
  diagnostics   from the episodes of the black-box table (<blackbox>/*.npz) and the group sizes (<data>/*.npz), with
                the functions of paper_v07/scripts/episodes.py, for the reference method and the black boxes:
                  natural    coverage after the size offset on the groups with exactly m + 1 rows, by dataset and level
                  crossing   share of the episodes whose three calibrated quantiles are out of order
                  band       band between the calibrated quantiles of the lowest and the highest level: share of the
                             queries inside and reduction of its mean width over the pooled predictor (%)
  folds         from <real>/*.json, by dataset and level, over folds and seeds: how often each backbone was selected
                (pick_bb), how often the linear family used backbone A (pick1), and how often the trained member is
                of the posterior kind, for the linear family and for the selected backbone
  runs          number of result files of each stage by dataset and level (to see what is complete)

Status: executed on 1 Dec 2026 on the episodes of seed 0 (results/diag/bb); its diagnostics equal those computed
for the manuscript from the same files.
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "paper_v07", "scripts"))

import episodes as EP  # noqa: E402

BOXES = ("Emb-MLP", "Emb-add", "LightGBM", "CatBoost", "GPB-FL", "GPB-TKC", "GPBtree-FL")
MEMBER = dict(A="fam1_a", B="fam1_b", T="fam1_t", TQ="fam1_tq", N="fam1_n")      # backbone -> its trained member


def names_in(folder):
    return sorted({os.path.basename(f).split("_tau")[0] for f in glob.glob(os.path.join(folder, "*_tau*_seed*.npz"))})


def jsonable(obj):
    if isinstance(obj, dict):
        return {(f"{k:g}" if isinstance(k, float) else str(k)): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    return obj


def diagnostics(folder, data, ref):
    names = names_in(folder)
    methods = [ref] + list(BOXES)
    return dict(ref=ref, datasets=names, natural=EP.natural_coverage(folder, data, names, ref),
                crossing=EP.crossing(folder, names, methods), band=EP.interval(folder, names, methods),
                min_episodes=EP.MIN_EPISODES, sizes=list(EP.SIZES), taus=list(EP.TAUS))


def folds(folder):
    out = defaultdict(lambda: dict(n=0, pick_bb=Counter(), pick1=Counter(), posterior_lin=0, posterior_bb=0))
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        js = json.load(open(f))
        for info in js.get("folds", []):
            v = info.get("v06") or {}
            if "pick1" not in v:
                continue
            rec = out[f"{js['name']}|{float(js['tau']):g}"]
            rec["n"] += 1
            rec["pick1"][v["pick1"]] += 1
            rec["pick_bb"][v.get("pick_bb", "?")] += 1
            lin = v.get("fam1_a" if v["pick1"] == "A" else "fam1_b") or {}
            sel = v.get(MEMBER.get(v.get("pick_bb"), "")) or {}
            rec["posterior_lin"] += int(lin.get("kind") == "posterior")
            rec["posterior_bb"] += int(sel.get("kind") == "posterior")
    return {k: dict(n=r["n"], pick_bb=dict(r["pick_bb"]), pick1=dict(r["pick1"]), posterior_lin=r["posterior_lin"],
                    posterior_bb=r["posterior_bb"]) for k, r in sorted(out.items())}


def runs(folder):
    c = Counter()
    for f in glob.glob(os.path.join(folder, "*_tau*_seed*.json")):
        base = os.path.basename(f)
        c[base.split("_seed")[0]] += 1
    return dict(sorted(c.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blackbox", default="results/blackbox_v06")
    ap.add_argument("--real", default="results/real_v06")
    ap.add_argument("--data", default="data")
    ap.add_argument("--ref", default="FAM1_BB")
    ap.add_argument("--out", default="docs/tablas_paper_extra.json")
    a = ap.parse_args()
    out = dict(diagnostics=diagnostics(a.blackbox, a.data, a.ref), folds=folds(a.real),
               runs=dict(real=runs(a.real), blackbox=runs(a.blackbox)),
               source=dict(blackbox=a.blackbox, real=a.real, ref=a.ref))
    with open(a.out, "w") as fh:
        json.dump(jsonable(out), fh, indent=1)
    d = out["diagnostics"]
    print(f"{a.out}: diagnostics for {d['datasets']}; fold records for {len(out['folds'])} pairs of dataset and level; "
          f"{os.path.getsize(a.out) / 1024:.0f} kB")
