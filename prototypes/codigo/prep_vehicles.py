"""Prepare the Craigslist vehicles data as a grouped regression problem: response log(price), group = model.
Run with:  python -I prep_vehicles.py <vehicles.csv> <out.npz>
"""
import sys

import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
cols = ["price", "year", "manufacturer", "model", "condition", "cylinders", "fuel", "odometer", "title_status",
        "transmission", "drive", "type", "paint_color", "state"]
df = pd.read_csv(src, usecols=cols, low_memory=False)
print("raw rows:", len(df), flush=True)
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["odometer"] = pd.to_numeric(df["odometer"], errors="coerce")
df = df[(df.price >= 1000) & (df.price <= 150000) & (df.year >= 1995) & (df.year <= 2026)
        & (df.odometer >= 100) & (df.odometer <= 400000)]
df = df.dropna(subset=["manufacturer", "model"])
df["model"] = df["model"].astype(str).str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
df = df[df.model.str.len() > 0]
df["grp"] = df["manufacturer"].astype(str).str.lower() + " | " + df["model"]
df = df.drop_duplicates(subset=["price", "year", "odometer", "grp", "state"])       # reposted listings
print("clean rows:", len(df), flush=True)
y = np.log(df.price.to_numpy(float))
num = pd.DataFrame(index=df.index)
num["age"] = df.year.max() - df.year
num["age2"] = num["age"] ** 2 / 100.0
num["log_odo"] = np.log(df.odometer)
cats = ["manufacturer", "condition", "cylinders", "fuel", "title_status", "transmission", "drive", "type", "state"]
d = df[cats].astype("string").fillna("NA")
for c in cats:                                           # rare levels of the moderate-cardinality features -> "other"
    vc = d[c].value_counts()
    d[c] = d[c].where(d[c].isin(vc.index[vc >= 200]), "other")
dum = pd.get_dummies(d, drop_first=True, dtype=float)
Xdf = pd.concat([num, dum], axis=1)
sd = Xdf.std(ddof=0)
Xdf = Xdf.loc[:, sd > 0]
X = np.column_stack([np.ones(len(df)), ((Xdf - Xdf.mean()) / Xdf.std(ddof=0)).to_numpy()])
gid = pd.factorize(df.grp)[0]
sizes = np.bincount(gid)
print(f"rows {y.size}, groups {sizes.size}, p {X.shape[1]}, median size {np.median(sizes):.0f}, "
      f"share singletons {np.mean(sizes == 1):.2f}, share of groups with <=3 rows {np.mean(sizes <= 3):.2f}, "
      f"share of ROWS in groups with <=3 rows {sizes[sizes <= 3].sum() / y.size:.2f}, max size {sizes.max()}")
print("groups by size: 1:", int((sizes == 1).sum()), " 2:", int((sizes == 2).sum()), " 3:", int((sizes == 3).sum()),
      " 4-7:", int(((sizes >= 4) & (sizes <= 7)).sum()), " 8-29:", int(((sizes >= 8) & (sizes <= 29)).sum()),
      " 30+:", int((sizes >= 30).sum()))
np.savez_compressed(out, y=y, X=X.astype(np.float32), gid=gid, cols=np.array(list(Xdf.columns)))
print("saved", out)
