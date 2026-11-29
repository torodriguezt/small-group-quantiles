# Raw data

`experiments/prep_data.py` turns each raw file into `data/<name>.npz`. `bash run_all.sh prep` does it for every
file it finds and skips the rest.

## In the repository

| File | Rows | Groups | Response | Preset |
|---|---|---|---|---|
| `airbnb.csv.gz` | 49,976 | 39,393 hosts (87% with one row) | `price`, already log(price) | `airbnb_bench` |
| `wages.csv.gz` | 28,013 | 4,696 persons (`idcode`) | `ln_wage`, already a log | `wages` |
| `au_anual_import_commodity.csv.gz` | 125,602 | 4,999 commodities (`commodity_id`) | `trade_usd`, in dollars; the preset takes the log | `auimport` |

They are unchanged copies from the `data/` folder of
[fabsig/Compare_ML_HighCardinality_Categorical_Variables](https://github.com/fabsig/Compare_ML_HighCardinality_Categorical_Variables),
the material of Sigrist (2023), "A Comparison of Machine Learning Methods for Data with High-Cardinality
Categorical Variables", [arXiv:2307.02071](https://arxiv.org/abs/2307.02071). Original sources and terms are in
[SOURCES_sigrist_benchmark.md](SOURCES_sigrist_benchmark.md), copied from that repository.

## Not in the repository: put them here by hand

| Expected path | What it is | Why it is not here |
|---|---|---|
| `raw/vehicles.csv` | Used-car listings, about 1.1 GB, one row per listing | Above GitHub's 100 MB limit per file |
| `raw/rossmann-store-sales/` (`train.csv`, `store.csv`) | Kaggle competition "Rossmann Store Sales" | Competition data, not ours to redistribute |
| `raw/winemag-data-130k-v2.csv` | Kaggle, "Wine Reviews" | Optional |
| `raw/flights.csv` | In R: `write.csv(nycflights13::flights, "flights.csv", row.names = FALSE)` | Optional |
| `raw/listings.csv.gz` | insideairbnb.com, detailed listings of one city (the proxy used in the prototypes) | Optional |

Any other location works through the environment variables of `run_all.sh` (`VEHICLES=/path/vehicles.csv`, ...).
The checkpoint needs at least five datasets: the three above plus vehicles and Rossmann.
