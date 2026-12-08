"""Query-aware IVF's training and test candidates at ell = ell_train, to
compare its cost on the learning queries with its cost on the test queries.

    OMP_NUM_THREADS=32 NUMBA_NUM_THREADS=32 python -m scripts.train_test llama-128-ip

For each size of query_aware.json up to MAX_SIZE and each ell_train, the
greedy (warm start, as recorded) is solved again up to that size, which must
reproduce the recorded training recall. A query probing ell_train lists
scans every entry of them, so the mean candidates over a set of queries at
a size is sum_j w_j |list j|, with w_j the share of the queries that probe
list j; for the test queries this must equal the recorded candidates at
ell_train. Writes results/<dataset>/train_test.json (see --out and
--centroids, as for scripts/query_aware.py).
"""
import argparse
import json
import os

import numpy as np

from qarep import ivf, placements as P, query_aware as qa
from scripts import common

MAX_SIZE = 3.0


def probe_share(routes, t):
    """The share of the queries that probe each list."""
    return np.bincount(routes.ravel(), minlength=t) / len(routes)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--out", default="results")
    ap.add_argument("--centroids", choices=list(common.CENTROIDS), default="base")
    args = ap.parse_args()
    log = common.Log()
    ds, t, centroids, learn, learn_gt, _ = common.setup(args.dataset, args.centroids, log)
    folder = os.path.join(args.out, ds.name)
    recorded = json.load(open(os.path.join(folder, "query_aware.json")))
    n = len(ds.base)
    m, k = learn_gt.shape
    home = P.home(ds.base, centroids)
    sizes = np.bincount(home, minlength=t)
    out = []
    for ell_train in sorted({r["params"]["ell_train"] for r in recorded["runs"]}):
        runs = [r for r in recorded["runs"] if r["params"]["ell_train"] == ell_train
                and r["entries_per_vector"] <= MAX_SIZE + 1e-9]
        most = max(r["params"]["copies"] for r in runs)
        learn_routes = ivf.route(learn, centroids, ds.metric, ell_train)
        test_routes = ivf.route(ds.test, centroids, ds.metric, ell_train)
        points, lists, new, n_demand = qa.greedy(home, learn_routes, learn_gt, t, max_copies=most)
        covered = np.concatenate([[0], np.cumsum(new)])
        w_learn, w_test = probe_share(learn_routes, t), probe_share(test_routes, t)
        # mean candidates after the first s copies: the home lists plus, for
        # each copy, the share of the queries that probe its list
        train_cand = sizes @ w_learn + np.concatenate([[0], np.cumsum(w_learn[lists])])
        test_cand = sizes @ w_test + np.concatenate([[0], np.cumsum(w_test[lists])])
        for r in runs:
            s = r["params"]["copies"]
            train_recall = 1 - (n_demand - covered[s]) / (m * k)
            row = r["rows"][0]
            assert row["ell"] == ell_train
            if abs(train_recall - r["train_recall"]) > 1e-9 or \
                    abs(test_cand[s] - row["entries"]) > 1e-6 * row["entries"]:
                raise SystemExit(f"ell_train {ell_train} copies {s}: training recall "
                                 f"{train_recall} (recorded {r['train_recall']}), test candidates "
                                 f"{test_cand[s]} (recorded {row['entries']})")
            out.append(dict(ell_train=ell_train, copies=s, size=r["entries_per_vector"],
                            train_recall=train_recall, test_recall=row["recall"],
                            train_candidates=float(train_cand[s]),
                            test_candidates=float(test_cand[s])))
        log(f"ell_train={ell_train}: {len(runs)} sizes up to {MAX_SIZE}; at the largest, "
            f"training recall {out[-1]['train_recall']:.4f} (test {out[-1]['test_recall']:.4f}), "
            f"candidates {out[-1]['train_candidates']:,.0f} (test {out[-1]['test_candidates']:,.0f})")
    with open(os.path.join(folder, "train_test.json"), "w") as f:
        json.dump(dict(dataset=ds.name, centroids=args.centroids, n=n, t=t, n_learn=m,
                       n_test=len(ds.test), rows=out), f, indent=1)
    log(f"wrote {folder}/train_test.json")


if __name__ == "__main__":
    main()
