"""Preparation of the real datasets as grouped regression problems: response y, design matrix X (intercept in
column 0, the other columns standardized and linearly independent) and integer group labels gid.

Presets (see PRESETS and experiments/prep_data.py):
  vehicles        Craigslist used cars (vehicles.csv). log price; group = manufacturer + model.
  rossmann        Kaggle Rossmann store sales (folder with train.csv and store.csv). log sales; group = store.
  airbnb_inside   Inside Airbnb listings.csv(.gz). log price; group = host.
  airbnb_bench    airbnb.csv.gz of the benchmark of Sigrist (2023). `price`, which in that file is already the
                  log price; group = host_id. This is the Airbnb dataset of Table 1 of the paper.
  wages           wages.csv.gz of the same benchmark. ln_wage; group = idcode.
  auimport        au_anual_import_commodity.csv.gz of the same benchmark. log trade_usd; group = commodity_id.
  wine            Kaggle wine reviews (winemag-data-130k-v2.csv). log price; group = winery.
  flights         nycflights13::flights exported to CSV. arrival delay in minutes; group = tail number.
  generic         any CSV: give the names of the response and of the grouping column.

Status: `vehicles`, `rossmann` and `airbnb_inside` reproduce the preparation that was run on 29 Nov 2026. For
`airbnb_bench`, `wages` and `auimport` the column names, the number of rows and groups and the scale of the
response were checked against the three files of the repository (they match Table 1 of the paper), but the
loaders themselves have not been executed. `wine` and `flights` rely on the documented column names only. Every
preset checks its columns and stops with the list it found.
"""
from __future__ import annotations

import json
import os

import numpy as np


def _pd():
    import pandas as pd
    return pd


def _require(df, cols, src):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"{src}: missing column(s) {missing}.\nColumns found: {list(df.columns)}")


def independent_columns(Z, tol=1e-9):
    """Indices of a maximal set of linearly independent columns of Z, by pivoted QR of its Gram matrix."""
    from scipy.linalg import qr
    if Z.shape[1] == 0:
        return []
    gram = Z.T @ Z / max(Z.shape[0], 1)
    R, piv = qr(gram, mode="r", pivoting=True)
    d = np.abs(np.diag(R))
    rank = int(np.sum(d > tol * max(d[0], 1e-300)))
    return sorted(int(j) for j in piv[:rank])


def build_X(num, cat=None, min_count=200, max_levels=None):
    """Design matrix from a frame of numeric columns and a frame of categorical columns.

    Numeric: missing values are replaced by the median and flagged in an extra column. Categorical: levels with
    fewer than min_count rows (and, if max_levels is given, all but the max_levels most frequent) are merged
    into "other"; then one-hot coding without the first level. Constant and linearly dependent columns are
    dropped, the rest are standardized and an intercept is added in column 0."""
    pd = _pd()
    out = pd.DataFrame(index=num.index)
    for c in num.columns:
        v = pd.to_numeric(num[c], errors="coerce").astype(float)
        if v.isna().all():
            continue
        if v.isna().any():
            out[f"{c}_na"] = v.isna().astype(float)
            v = v.fillna(v.median())
        out[str(c)] = v
    if cat is not None and cat.shape[1] > 0:
        d = cat.astype("string").fillna("NA")
        for c in d.columns:
            vc = d[c].value_counts()
            keep = vc.index[vc >= min_count]
            if max_levels is not None:
                keep = keep[:max_levels]
            d[c] = d[c].where(d[c].isin(keep), "other")
        out = pd.concat([out, pd.get_dummies(d, drop_first=True, dtype=float)], axis=1)
    sd = out.std(ddof=0)
    out = out.loc[:, sd > 0]
    Z = ((out - out.mean()) / out.std(ddof=0)).to_numpy(float)
    keep = independent_columns(Z)
    X = np.column_stack([np.ones(Z.shape[0]), Z[:, keep]])
    return X, [str(out.columns[j]) for j in keep]


def cap_groups(df, key, k, seed=0):
    """At most k uniformly random rows per value of `key`."""
    pd = _pd()
    rng = np.random.default_rng(seed)
    u = pd.Series(rng.random(len(df)), index=df.index)
    return df.loc[u.groupby(df[key]).rank(method="first") <= k]


def finish(name, y, X, cols, groups):
    pd = _pd()
    gid = pd.factorize(np.asarray(groups))[0].astype(np.int64)
    sizes = np.bincount(gid)
    meta = dict(name=name, rows=int(y.size), groups=int(sizes.size), p=int(X.shape[1]),
                median_size=float(np.median(sizes)), share_singletons=float(np.mean(sizes == 1)),
                share_groups_le3=float(np.mean(sizes <= 3)), max_size=int(sizes.max()),
                groups_ge2=int(np.sum(sizes >= 2)), groups_ge6=int(np.sum(sizes >= 6)),
                groups_ge11=int(np.sum(sizes >= 11)), response_sd=float(np.std(y)))
    return dict(y=np.asarray(y, float), X=X, gid=gid, cols=cols, meta=meta)


def save_npz(path, d):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    np.savez_compressed(path, y=d["y"].astype(np.float64), X=d["X"].astype(np.float32),
                        gid=d["gid"].astype(np.int64), cols=np.array([str(c) for c in d["cols"]]))
    with open(os.path.splitext(path)[0] + ".json", "w") as fh:
        json.dump(d["meta"], fh, indent=1)


def load_npz(path):
    d = np.load(path, allow_pickle=False)
    return d["y"].astype(float), d["X"].astype(float), d["gid"].astype(np.int64)


# ------------------------------------------------------------------------------------------ presets


def prep_vehicles(src, **_):
    pd = _pd()
    cols = ["price", "year", "manufacturer", "model", "condition", "cylinders", "fuel", "odometer",
            "title_status", "transmission", "drive", "type", "paint_color", "state"]
    df = pd.read_csv(src, usecols=lambda c: c in cols, low_memory=False)
    _require(df, ["price", "year", "manufacturer", "model", "odometer", "state"], src)
    for c in ("price", "year", "odometer"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df.price >= 1000) & (df.price <= 150000) & (df.year >= 1995) & (df.year <= 2026)
            & (df.odometer >= 100) & (df.odometer <= 400000)]
    df = df.dropna(subset=["manufacturer", "model"]).copy()
    df["model"] = df["model"].astype(str).str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
    df = df[df.model.str.len() > 0]
    df["grp"] = df["manufacturer"].astype(str).str.lower() + " | " + df["model"]
    df = df.drop_duplicates(subset=["price", "year", "odometer", "grp", "state"])        # reposted listings
    num = pd.DataFrame(index=df.index)
    num["age"] = df.year.max() - df.year
    num["age2"] = num["age"] ** 2 / 100.0
    num["log_odo"] = np.log(df.odometer)
    cats = [c for c in ("manufacturer", "condition", "cylinders", "fuel", "title_status", "transmission", "drive",
                        "type", "state") if c in df.columns]
    X, names = build_X(num, df[cats], min_count=200)
    return finish("vehicles", np.log(df.price.to_numpy(float)), X, names, df.grp)


def prep_rossmann(src, max_rows_per_group=120, seed=0, **_):
    """src: folder with train.csv and store.csv. Open days with positive sales; at most 120 random days per
    store (the many-small-groups regime is created by the m-shot protocol)."""
    pd = _pd()
    tr = pd.read_csv(os.path.join(src, "train.csv"), low_memory=False, dtype={"StateHoliday": str})
    st = pd.read_csv(os.path.join(src, "store.csv"))
    _require(tr, ["Store", "DayOfWeek", "Date", "Sales", "Open", "Promo", "StateHoliday", "SchoolHoliday"], src)
    tr = tr[(tr.Open == 1) & (tr.Sales > 0)].copy()
    tr = cap_groups(tr, "Store", max_rows_per_group, seed)
    df = tr.merge(st, on="Store", how="left")
    d = pd.to_datetime(df.Date)
    num = pd.DataFrame(index=df.index)
    num["promo"] = df.Promo.astype(float)
    num["state_hol"] = (df.StateHoliday != "0").astype(float)
    num["school_hol"] = df.SchoolHoliday.astype(float)
    num["promo2"] = df.Promo2.astype(float)
    num["log_comp"] = np.log1p(pd.to_numeric(df.CompetitionDistance, errors="coerce"))
    num["trend"] = (d - d.min()).dt.days / 365.0
    cat = pd.DataFrame({"dow": df.DayOfWeek.astype(str), "month": d.dt.month.astype(str),
                        "stype": df.StoreType.astype(str), "assort": df.Assortment.astype(str)}, index=df.index)
    X, names = build_X(num, cat, min_count=1)
    return finish("rossmann", np.log(df.Sales.to_numpy(float)), X, names, df.Store)


def prep_airbnb_inside(src, **_):
    """Inside Airbnb listings file (the detailed listings.csv.gz of one city)."""
    pd = _pd()
    df = pd.read_csv(src, low_memory=False)
    _require(df, ["price", "host_id", "accommodates", "room_type", "latitude", "longitude"], src)
    price = pd.to_numeric(df["price"].astype(str).str.replace(r"[\$,]", "", regex=True), errors="coerce")
    df = df.assign(price_num=price)
    df = df[(df.price_num >= 10) & (df.price_num <= 10000) & df.host_id.notna()].copy()
    num = pd.DataFrame(index=df.index)
    num["log_acc"] = np.log(pd.to_numeric(df.accommodates, errors="coerce").clip(lower=1))
    for c in ("bedrooms", "beds", "bathrooms"):
        if c in df.columns:
            num[c] = pd.to_numeric(df[c], errors="coerce")
    if "minimum_nights" in df.columns:
        mn = pd.to_numeric(df.minimum_nights, errors="coerce").fillna(30)
        num["log_minn"] = np.log1p(mn)
        num["minn30"] = (mn >= 30).astype(float)
    if "number_of_reviews" in df.columns:
        num["log_rev"] = np.log1p(pd.to_numeric(df.number_of_reviews, errors="coerce").fillna(0))
    if "review_scores_rating" in df.columns:
        num["rating"] = pd.to_numeric(df.review_scores_rating, errors="coerce")
    if "availability_365" in df.columns:
        num["avail"] = pd.to_numeric(df.availability_365, errors="coerce").fillna(0) / 365
    if "host_is_superhost" in df.columns:
        num["superhost"] = (df.host_is_superhost == "t").astype(float)
    num["lat"] = pd.to_numeric(df.latitude, errors="coerce")
    num["lon"] = pd.to_numeric(df.longitude, errors="coerce")
    area = next((c for c in ("neighbourhood_group_cleansed", "neighbourhood_cleansed")
                 if c in df.columns and df[c].notna().any()), None)
    cat = df[["room_type"] + ([area] if area else [])]
    X, names = build_X(num, cat, min_count=max(50, len(df) // 500), max_levels=30)
    return finish("airbnb_inside", np.log(df.price_num.to_numpy(float)), X, names, df.host_id)


def prep_generic(src, target, group, log_target=False, drop=(), min_count=None, max_levels=30,
                 max_rows_per_group=None, seed=0, sep=",", name="generic", **_):
    """Any CSV (optionally .gz). Numeric and boolean columns are used as they are; text columns are treated as
    categorical, except those with more distinct values than half the rows (identifiers, free text), which are
    dropped. Give in `drop` every column that must not be a covariate."""
    pd = _pd()
    df = pd.read_csv(src, low_memory=False, sep=sep)
    _require(df, [target, group], src)
    y = pd.to_numeric(df[target], errors="coerce")
    ok = y.notna() & df[group].notna()
    if log_target:
        ok &= y > 0
    df = df.loc[ok].copy()
    if max_rows_per_group:
        df = cap_groups(df, group, int(max_rows_per_group), seed)
    y = pd.to_numeric(df[target], errors="coerce").to_numpy(float)
    y = np.log(y) if log_target else y
    feats = df.drop(columns=[target, group] + [c for c in drop if c in df.columns])
    is_num = [pd.api.types.is_numeric_dtype(feats[c]) or pd.api.types.is_bool_dtype(feats[c]) for c in feats.columns]
    num = feats[[c for c, n in zip(feats.columns, is_num) if n]].astype(float)
    cat_cols = [c for c, n in zip(feats.columns, is_num) if not n and feats[c].nunique(dropna=True) <= 0.5 * len(feats)]
    mc = max(50, len(df) // 1000) if min_count is None else int(min_count)
    X, names = build_X(num, feats[cat_cols], min_count=mc, max_levels=max_levels)
    return finish(name, y, X, names, df[group])


def _only(kw, *names):
    return {k: v for k, v in kw.items() if k in names and v is not None}


_GENERIC_OPTIONS = ("min_count", "max_levels", "max_rows_per_group", "seed", "sep")


def prep_airbnb_bench(src, **kw):
    """airbnb.csv.gz of the benchmark repository: 49,976 listings, 39,393 hosts, 196 covariates. The column
    `price` of that file is ALREADY the logarithm of the price (minimum 2.30 = log 10, median 4.66), so no
    transformation is applied. Checked against the file on 29 Nov 2026."""
    return prep_generic(src, target="price", group="host_id", log_target=False, name="airbnb",
                        **_only(kw, *_GENERIC_OPTIONS))


def prep_wages(src, **kw):
    return prep_generic(src, target="ln_wage", group="idcode", name="wages", **_only(kw, *_GENERIC_OPTIONS))


def prep_auimport(src, **kw):
    return prep_generic(src, target="trade_usd", group="commodity_id", log_target=True,
                        drop=("comm_code", "commodity"), name="auimport", **_only(kw, *_GENERIC_OPTIONS))


def prep_wine(src, **_):
    pd = _pd()
    df = pd.read_csv(src, low_memory=False)
    _require(df, ["price", "points", "winery", "country", "province", "variety"], src)
    df = df.drop_duplicates(subset=[c for c in ("title", "description", "price", "points", "winery") if c in df.columns])
    df["price"] = pd.to_numeric(df.price, errors="coerce")
    df = df[(df.price > 0) & df.winery.notna()].copy()
    num = pd.DataFrame({"points": pd.to_numeric(df.points, errors="coerce")}, index=df.index)
    cat = df[[c for c in ("country", "province", "variety", "taster_name", "region_1") if c in df.columns]]
    X, names = build_X(num, cat, min_count=150, max_levels=40)
    return finish("wine", np.log(df.price.to_numpy(float)), X, names, df.winery.astype(str).str.lower().str.strip())


def prep_flights(src, max_rows_per_group=150, seed=0, **_):
    """nycflights13::flights written to CSV, e.g. in R: write.csv(nycflights13::flights, "flights.csv",
    row.names = FALSE). Response: arrival delay in minutes. Departure delay and air time are not used as
    covariates because they are observed after the flight has started."""
    pd = _pd()
    df = pd.read_csv(src, low_memory=False)
    _require(df, ["arr_delay", "tailnum", "month", "day", "carrier", "origin", "dest", "distance", "hour"], src)
    df = df[df.arr_delay.notna() & df.tailnum.notna()].copy()
    if max_rows_per_group:
        df = cap_groups(df, "tailnum", int(max_rows_per_group), seed)
    year = df["year"] if "year" in df.columns else pd.Series(2013, index=df.index)
    date = pd.to_datetime(pd.DataFrame({"year": year, "month": df.month, "day": df.day}), errors="coerce")
    hour = pd.to_numeric(df.hour, errors="coerce").astype(float)
    num = pd.DataFrame({"log_dist": np.log(pd.to_numeric(df.distance, errors="coerce").astype(float)),
                        "hour": hour, "hour2": (hour - 12.0) ** 2 / 10.0}, index=df.index)
    cat = pd.DataFrame({"carrier": df.carrier.astype(str), "origin": df.origin.astype(str),
                        "dest": df.dest.astype(str), "month": df.month.astype(int).astype(str),
                        "wday": date.dt.dayofweek.astype("Int64").astype(str)}, index=df.index)
    X, names = build_X(num, cat, min_count=200, max_levels=40)
    return finish("flights", df.arr_delay.to_numpy(float), X, names, df.tailnum.astype(str))


PRESETS = dict(vehicles=prep_vehicles, rossmann=prep_rossmann, airbnb_inside=prep_airbnb_inside,
               airbnb_bench=prep_airbnb_bench, wages=prep_wages, auimport=prep_auimport, wine=prep_wine,
               flights=prep_flights, generic=prep_generic)
