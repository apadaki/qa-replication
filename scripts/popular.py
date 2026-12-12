"""A query-popularity baseline: scan the R base vectors that occur most often
among the learning queries' nearest neighbours.

    python -m scripts.popular llama-128-ip

A base vector's mass is the number of learning queries that have it among
their k nearest neighbours. The index is the R vectors of most mass (ties by
id), searched exhaustively, so a test query scans R candidates and finds
exactly those of its neighbours that are among them: recall against R is
exact. Reports the smallest R reaching each recall target next to the
candidates of vanilla IVF and query-aware IVF (from an index of vanilla IVF
and from an empty one, size at most 3 and with no cap) at that target, from
the recorded exact results. Writes results/<dataset>/popular.json, with
recall at R log-spaced from k to n and at the smallest R of each target.
"""
import argparse
import json
import math
import os

import h5py
import numpy as np

from qarep import data
from scripts.common import TARGETS

GRID = 200        # R values stored for the curve, log-spaced from k to n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    # only the neighbour lists are needed (data.load reads the same arrays)
    with h5py.File(os.path.join(data.VIBE_DIR, args.dataset + ".hdf5"), "r") as f:
        n, k = len(f["train"]), 100
        gt = f["neighbors"][:, :k].astype(np.int64)
        learn_gt = f["learn_neighbors"][:, :k].astype(np.int64)
    m = len(learn_gt)
    mass = np.bincount(learn_gt.ravel(), minlength=n)
    order = np.argsort(-mass, kind="stable")
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n)
    # the rank of each test (query, neighbour) pair: recall(R) is the share below R
    pairs = np.sort(rank[gt].ravel())
    recall = lambda r: np.searchsorted(pairs, r) / len(pairs)
    smallest = lambda target: int(pairs[math.ceil(target * len(pairs) - 1e-9) - 1]) + 1

    folder = os.path.join(args.out, args.dataset)
    load = lambda name: (json.load(open(os.path.join(folder, name)))
                         if os.path.exists(os.path.join(folder, name)) else None)
    base, warm, cold = load("baselines.json"), load("query_aware.json"), load("query_aware_cold.json")
    entries = lambda b: None if b is None else b["entries"]
    picks = []
    for target in TARGETS:
        r = smallest(target)
        row = dict(target=target, R=r, recall=recall(r), size=r / n)
        for cap in ("3.00", "none"):
            row[f"ivf_{cap}"] = entries(base["curve"][cap][f"{target:g}"].get("ivf"))
            row[f"query_aware_{cap}"] = entries(warm["curve"][cap][f"{target:g}"])
            if cold:
                row[f"query_aware_cold_{cap}"] = entries(cold["curve"][cap][f"{target:g}"])
        picks.append(row)

    grid = np.unique(np.r_[np.round(np.geomspace(k, n, GRID)), [p["R"] for p in picks]]
                     .astype(np.int64))
    out = dict(dataset=args.dataset, n=n, k=k, n_learn=m, n_test=len(gt),
               support=int((mass > 0).sum()), mass_top=mass[order[:10]].tolist(),
               curve=dict(R=grid.tolist(), recall=recall(grid).tolist()), picks=picks)
    with open(os.path.join(folder, "popular.json"), "w") as f:
        json.dump(out, f, indent=1)

    print(f"{args.dataset}: n={n:,}, {m:,} learning queries; {out['support']:,} base vectors "
          f"({out['support'] / n:.1%}) are among some learning query's {k} nearest")
    print(f"{'recall':>6} {'R':>9} {'size':>6} | candidates of query-aware IVF (<=3x, no cap; "
          f"cold <=3x, no cap) and vanilla IVF")
    fmt = lambda v: "-" if v is None else f"{v:,.0f}"
    for p in picks:
        print(f"{p['target']:6} {p['R']:9,} {p['size']:6.3f} | {fmt(p['query_aware_3.00']):>8} "
              f"{fmt(p['query_aware_none']):>8}  {fmt(p.get('query_aware_cold_3.00')):>8} "
              f"{fmt(p.get('query_aware_cold_none')):>8}  {fmt(p['ivf_3.00']):>8}")


if __name__ == "__main__":
    main()
