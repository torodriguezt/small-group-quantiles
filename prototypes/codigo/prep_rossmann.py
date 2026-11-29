"""Rossmann store sales as a grouped regression: response log(sales) on open days, group = store.
Every store has hundreds of days, so the many-small-groups regime is created by the m-shot protocol
(m random days of a store as support). Run:  python -I prep_rossmann.py <dir with train.csv, store.csv> <out.npz>
"""
import sys
import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
tr = pd.read_csv(f"{src}/train.csv", low_memory=False, dtype={"StateHoliday": str})
st = pd.read_csv(f"{src}/store.csv")
tr = tr[(tr.Open == 1) & (tr.Sales > 0)].copy()
rng = np.random.default_rng(0)
tr["u"] = rng.random(len(tr))
tr = tr.sort_values(["Store", "u"]).groupby("Store").head(120)          # at most 120 random days per store
df = tr.merge(st, on="Store", how="left")
d = pd.to_datetime(df.Date)
num = pd.DataFrame(index=df.index)
num["promo"] = df.Promo.astype(float)
num["state_hol"] = (df.StateHoliday != "0").astype(float)
num["school_hol"] = df.SchoolHoliday.astype(float)
num["promo2"] = df.Promo2.astype(float)
cd = df.CompetitionDistance
num["log_comp"] = np.log1p(cd.fillna(cd.median()))
num["comp_na"] = cd.isna().astype(float)
num["trend"] = (d - d.min()).dt.days / 365.0
cat = pd.DataFrame({"dow": df.DayOfWeek.astype(str), "month": d.dt.month.astype(str), "stype": df.StoreType.astype(str),
                    "assort": df.Assortment.astype(str)})
Xdf = pd.concat([num, pd.get_dummies(cat, drop_first=True, dtype=float)], axis=1)
Xdf = Xdf.loc[:, Xdf.std(ddof=0) > 0]
X = np.column_stack([np.ones(len(df)), ((Xdf - Xdf.mean()) / Xdf.std(ddof=0)).to_numpy()])
y = np.log(df.Sales.to_numpy(float))
gid = pd.factorize(df.Store)[0]
print(f"rows {y.size}, stores {gid.max() + 1}, p {X.shape[1]}, rows per store: min {np.bincount(gid).min()}, max {np.bincount(gid).max()}")
np.savez_compressed(out, y=y, X=X.astype(np.float32), gid=gid, cols=np.array(list(Xdf.columns)))
