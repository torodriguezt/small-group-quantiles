"""Prepare a real dataset as <out>.npz (y, X, gid, column names) plus <out>.json with its description.

  python experiments/prep_data.py vehicles      --src raw/vehicles.csv                     --out data/vehicles.npz
  python experiments/prep_data.py rossmann      --src raw/rossmann-store-sales             --out data/rossmann.npz
  python experiments/prep_data.py airbnb_bench  --src raw/airbnb.csv.gz                    --out data/airbnb.npz
  python experiments/prep_data.py wages         --src raw/wages.csv.gz                     --out data/wages.npz
  python experiments/prep_data.py auimport      --src raw/au_anual_import_commodity.csv.gz --out data/auimport.npz
  python experiments/prep_data.py wine          --src raw/winemag-data-130k-v2.csv         --out data/wine.npz
  python experiments/prep_data.py flights       --src raw/flights.csv                      --out data/flights.npz
  python experiments/prep_data.py airbnb_inside --src raw/listings.csv.gz                  --out data/airbnb_nyc.npz
  python experiments/prep_data.py generic       --src file.csv --target y --group id [--log-target] [--drop a b]

Where the files come from
  airbnb.csv.gz, wages.csv.gz, au_anual_import_commodity.csv.gz: folder data/ of
      https://github.com/fabsig/Compare_ML_HighCardinality_Categorical_Variables  (Sigrist, 2023)
  winemag-data-130k-v2.csv: Kaggle, "Wine Reviews" (zynicide/wine-reviews)
  flights.csv: in R, write.csv(nycflights13::flights, "flights.csv", row.names = FALSE)
  listings.csv.gz: insideairbnb.com, detailed listings of one city

After writing the file the script prints the number of rows and groups and the share of small groups: compare
them with Table 1 of the paper (Airbnb 49,976 rows and 39,393 hosts; Wages 28,013 and 4,696; AUimport 125,602 and
4,999) to make sure the right response and grouping column were used. In airbnb.csv.gz the column `price` is
already the log price, so the preset does not transform it; in the AU import file `trade_usd` is in dollars and
the preset takes its logarithm.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from teb.datasets import PRESETS, save_npz  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preset", choices=sorted(PRESETS))
    ap.add_argument("--src", required=True, help="file (or folder, for rossmann) with the raw data")
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--target", help="generic: name of the response column")
    ap.add_argument("--group", help="generic: name of the grouping column")
    ap.add_argument("--log-target", action="store_true", help="generic: use log(response), dropping non-positive values")
    ap.add_argument("--drop", nargs="*", default=[], help="generic: columns that must not be covariates")
    ap.add_argument("--sep", default=",", help="generic: column separator")
    ap.add_argument("--min-count", type=int, default=None, help="rows a categorical level needs to keep its own dummy")
    ap.add_argument("--max-levels", type=int, default=None, help="largest number of levels kept per categorical column")
    ap.add_argument("--max-rows-per-group", type=int, default=None, help="random cap on the rows of each group")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    kw = dict(seed=a.seed)
    for key in ("min_count", "max_levels", "max_rows_per_group"):
        if getattr(a, key) is not None:
            kw[key] = getattr(a, key)
    if a.preset == "generic":
        if not a.target or not a.group:
            ap.error("generic needs --target and --group")
        kw.update(target=a.target, group=a.group, log_target=a.log_target, drop=tuple(a.drop), sep=a.sep,
                  name=os.path.splitext(os.path.basename(a.out))[0])
    elif a.preset in ("airbnb_bench", "wages", "auimport"):
        kw.update(sep=a.sep)
    d = PRESETS[a.preset](a.src, **kw)
    save_npz(a.out, d)
    print(json.dumps(d["meta"], indent=1))
    print(f"covariates ({len(d['cols'])}): {', '.join(d['cols'][:25])}{' ...' if len(d['cols']) > 25 else ''}")
    print("written:", a.out)


if __name__ == "__main__":
    main()
