"""Add the methods of experiments/run_addon.py to copies of the main results.

  python experiments/merge_addon.py
        reads   results/real_v06      + results/real_addon      -> results/real_v06_plus
                results/blackbox_v06  + results/blackbox_addon  -> results/blackbox_v06_plus
  python experiments/aggregate_v06.py --ref FAM1_BB --real results/real_v06_plus --blackbox results/blackbox_v06_plus

Nothing is changed in the main folders. A run (dataset, level, seed) is merged only if the add-on has it and its
controls agree with the main run: same groups (closed-form protocol) or same episodes (black-box table), and the
same numbers for the methods that both runs scored (pooled, BLUP and, in the closed-form protocol, OS, MODE_EB and
EB). A run without add-on, or whose controls differ, is copied as it is and reported: the aggregation then drops
it or keeps it according to its own rule (it uses the runs whose list of methods equals that of the first one).

Status: executed on 1 Dec 2026 on the closed-form runs of Wages (see docs/BITACORA.md).
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np

TOL = 1e-8


def close(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=TOL, atol=TOL, equal_nan=True))


def merge_real(base, addon):
    """(json, arrays) of the merged run, or a string with the reason why it cannot be merged."""
    jb, ja = json.load(open(base + ".json")), json.load(open(addon + ".json"))
    zb, za = np.load(base + ".npz", allow_pickle=False), np.load(addon + ".npz", allow_pickle=False)
    mb, ma = [str(x) for x in zb["methods"]], [str(x) for x in za["methods"]]
    common, new = [m for m in ma if m in mb], [m for m in ma if m not in mb]
    if not new:
        return "the add-on has no new method"
    out = {k: zb[k] for k in zb.files}
    for m in jb["sizes"]:
        if f"g_{m}" not in zb.files:
            continue
        if f"g_{m}" not in za.files or not np.array_equal(zb[f"g_{m}"], za[f"g_{m}"]):
            return f"size {m}: the tested groups differ"
        for key in ("L", "C", "R"):
            B, A = zb[f"{key}_{m}"], za[f"{key}_{m}"]
            for c in common:
                if not close(B[:, mb.index(c)], A[:, ma.index(c)]):
                    return f"size {m}: the control {c} differs ({key})"
            out[f"{key}_{m}"] = np.column_stack([B] + [A[:, ma.index(n)] for n in new])
        cb, ca = jb["by_m"][str(m)], ja["by_m"][str(m)]
        for key in ("loss", "cov", "raw_cov", "cov_by_tercile"):
            for n in new:
                cb[key][n] = ca[key][n]
    out["methods"] = np.array(mb + new)
    jb["methods"] = mb + new
    jb["addon"] = dict(methods=new, controls=common, seconds=ja.get("seconds"))
    return jb, out


def merge_blackbox(base, addon):
    jb, ja = json.load(open(base + ".json")), json.load(open(addon + ".json"))
    zb, za = np.load(base + ".npz", allow_pickle=False), np.load(addon + ".npz", allow_pickle=False)
    mb, ma = [str(x) for x in zb["methods"]], [str(x) for x in za["methods"]]
    common, new = [m for m in ma if m in mb], [m for m in ma if m not in mb]
    if not new:
        return "the add-on has no new method"
    for key in ("m", "g", "fold", "rep"):
        if not np.array_equal(zb[key], za[key]):
            return f"the episodes differ ({key})"
    for c in common:
        if not close(zb["RAW"][:, mb.index(c)], za["RAW"][:, ma.index(c)]):
            return f"the control {c} differs"
    out = {k: zb[k] for k in zb.files}
    for key in ("RAW", "ADJ_SIZE", "ADJ_GLOBAL"):
        out[key] = np.column_stack([zb[key]] + [za[key][:, ma.index(n)] for n in new])
    out["methods"] = np.array(mb + new)
    for m, cb in jb["by_m"].items():
        ca = ja["by_m"].get(m)
        if ca is None:
            return f"size {m} is missing in the add-on"
        for key in ("raw_cov", "loss_size", "cov_size", "loss_global", "cov_global"):
            for n in new:
                cb[key][n] = ca[key].get(n)
    jb["methods"] = mb + new
    jb.setdefault("fit_seconds", {}).update({n: v for n, v in ja.get("fit_seconds", {}).items() if n in new})
    if ja.get("tuned"):
        jb.setdefault("tuned", {}).update(ja["tuned"])
    jb["addon"] = dict(methods=new, controls=common, seconds=ja.get("seconds"))
    return jb, out


def merge_folder(base, addon, out, merge):
    os.makedirs(out, exist_ok=True)
    done, kept = 0, []
    for f in sorted(glob.glob(os.path.join(base, "*.json"))):
        stem = os.path.basename(f)[:-5]
        b, a = os.path.join(base, stem), os.path.join(addon, stem)
        if not os.path.exists(b + ".npz"):
            continue
        res = "no add-on run" if not (os.path.exists(a + ".json") and os.path.exists(a + ".npz")) else merge(b, a)
        if isinstance(res, str):
            kept.append(f"{stem}: {res}")
            shutil.copyfile(b + ".json", os.path.join(out, stem + ".json"))
            shutil.copyfile(b + ".npz", os.path.join(out, stem + ".npz"))
            continue
        js, arrays = res
        with open(os.path.join(out, stem + ".json"), "w") as fh:
            json.dump(js, fh, indent=1, default=float)
        np.savez_compressed(os.path.join(out, stem + ".npz"), **arrays)
        done += 1
    print(f"{base} + {addon} -> {out}: {done} runs merged, {len(kept)} copied without the add-on")
    for line in kept:
        print("   NOT MERGED", line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", default="results/real_v06")
    ap.add_argument("--real-addon", default="results/real_addon")
    ap.add_argument("--blackbox", default="results/blackbox_v06")
    ap.add_argument("--blackbox-addon", default="results/blackbox_addon")
    ap.add_argument("--suffix", default="_plus")
    a = ap.parse_args()
    if os.path.isdir(a.real) and os.path.isdir(a.real_addon):
        merge_folder(a.real, a.real_addon, a.real.rstrip("/") + a.suffix, merge_real)
    if os.path.isdir(a.blackbox) and os.path.isdir(a.blackbox_addon):
        merge_folder(a.blackbox, a.blackbox_addon, a.blackbox.rstrip("/") + a.suffix, merge_blackbox)
