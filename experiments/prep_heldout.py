"""Prepare the held-out datasets: three files of the benchmark of Sigrist (2023) that were NOT used to design the
methods of v0.6 (backbone selection, kernel weights). See docs/HELDOUT.md for the protocol, which was written before
any method was run on them.

  python experiments/prep_heldout.py [--raw raw/heldout] [--out data]

Files (folder data/ of github.com/fabsig/Compare_ML_HighCardinality_Categorical_Variables), response and group as in
that benchmark's run_experiments.R; the family handles one grouping factor, so the benchmark's other categorical
variables are dropped and the one with the most levels that is not almost unique is the group:

  imdb.csv.gz     response score               group director_id   dropped: type_id
  news.csv.gz     response log(Facebook + 1)   group source_id     dropped: title_id (almost one level per row),
                  rows with Facebook < 0 (not collected) removed    GooglePlus, LinkedIn, identifiers and text
  spotify.csv.gz  response danceability        group artist_id     dropped: album_id, playlist_id, subgenre_id,
                                                                   identifiers and text

The fourth unused file, poverty.csv.gz, has a binary response and is not usable for quantiles; InstEval and Rossmann
are not in that folder (Rossmann is already one of the five design datasets).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from teb.datasets import build_X, finish, save_npz  # noqa: E402

SPEC = dict(
    imdb=dict(target="score", group="director_id", drop=("type_id",), transform=None),
    news=dict(target="Facebook", group="source_id", transform="log1p",
              drop=("title_id", "GooglePlus", "LinkedIn", "IDLink", "Title", "Headline", "Source", "Topic", "PublishDate")),
    spotify=dict(target="danceability", group="artist_id", transform=None,
                 drop=("album_id", "playlist_id", "subgenre_id", "track_id", "track_artist", "track_album_id",
                       "track_album_release_date", "pl_subgenres", "playlist_ids")),
)


def prepare(name, raw):
    sp = SPEC[name]
    df = pd.read_csv(os.path.join(raw, f"{name}.csv.gz"), low_memory=False)
    y = pd.to_numeric(df[sp["target"]], errors="coerce")
    ok = y.notna() & df[sp["group"]].notna()
    if sp["transform"] == "log1p":
        ok &= y >= 0
    df, y = df.loc[ok], y.loc[ok].to_numpy(float)
    if sp["transform"] == "log1p":
        y = np.log1p(y)
    feats = df.drop(columns=[sp["target"], sp["group"]] + [c for c in sp["drop"] if c in df.columns])
    non_numeric = [c for c in feats.columns if not pd.api.types.is_numeric_dtype(feats[c])]
    if non_numeric:
        raise SystemExit(f"{name}: non-numeric covariates left: {non_numeric}")
    X, cols = build_X(feats.astype(float))
    return finish(name, y, X, cols, df[sp["group"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="raw/heldout")
    ap.add_argument("--out", default="data")
    ap.add_argument("--only", nargs="+", choices=sorted(SPEC), default=sorted(SPEC))
    a = ap.parse_args()
    for name in a.only:
        d = prepare(name, a.raw)
        save_npz(os.path.join(a.out, f"{name}.npz"), d)
        sizes = np.bincount(d["gid"])
        d["meta"]["groups_with_at_least"] = {str(k): int(np.sum(sizes >= k)) for k in (2, 3, 4, 6, 11)}
        with open(os.path.join(a.out, f"{name}.json"), "w") as fh:
            json.dump(d["meta"], fh, indent=1)
        print(name, json.dumps(d["meta"]))
