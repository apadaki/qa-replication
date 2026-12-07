"""Query-aware placement at every size up to full coverage, on one VIBE dataset.

    OMP_NUM_THREADS=32 NUMBA_NUM_THREADS=32 python -m scripts.query_aware llama-128-ip

Same clustering, probe rule and exact evaluation as scripts/baselines.py. For
each training probe count ell_train, the greedy is solved once on the learning
queries, until every demand pair is covered, and each size of SIZES is a
prefix of its order, scored at every search ell >= ell_train. Then, as in
scripts/baselines.py, the cheapest configuration reaching recall TARGET is
picked under each size cap (every size of SIZES, and none), and under caps 3
and none also the cheapest reaching each of TARGETS. Every pick is built as a
faiss index, timed and checked against the exact recall, unless the index
would exceed MAX_INDEX_GB; the picks of one ell_train share an index that
grows along the greedy order.

    --start empty         cold start: the greedy starts from an empty index,
                          not from vanilla IVF (see qarep/query_aware.py)
    --learn-fraction F    the greedy sees only a random fraction F of its
                          learning queries (nested: smaller fractions are
                          subsets of larger ones); exact evaluation only

Writes results/<dataset>/query_aware[_cold][_learn<percent>].json.
"""
import argparse
import json
import math
import os
import time

import numpy as np

from qarep import ivf, placements as P, query_aware as qa
from scripts import common
from scripts.common import TARGET, TARGETS, CURVE_CAPS, caps_key

ELL_TRAIN = (1, 2, 4)
# entries per vector; past 3 the steps widen, and the greedy's last copy
# (full coverage) is always scored as well
SIZES = np.round(np.r_[np.arange(0.05, 1, 0.05), np.arange(1, 3, 0.02),
                       np.arange(3, 5, 0.1), np.arange(5, 10, 0.25),
                       np.arange(10, 20, 0.5), np.arange(20, 100, 1),
                       np.arange(100, 1001, 10)], 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--out", default="results")
    ap.add_argument("--centroids", choices=list(common.CENTROIDS), default="base",
                    help="what k-means runs on: " + "; ".join(
                        f"{k}: {v}" for k, v in common.CENTROIDS.items()))
    ap.add_argument("--start", choices=["home", "empty"], default="home",
                    help="start the greedy from vanilla IVF (the paper) or from "
                         "an empty index")
    ap.add_argument("--learn-fraction", type=float, default=1.0)
    args = ap.parse_args()
    log = common.Log()
    warm, ablation = args.start == "home", args.learn_fraction < 1

    ds, t, centroids, learn, learn_gt, kmeans = common.setup(
        args.dataset, args.centroids, log)
    n, d = ds.base.shape
    if ablation:
        keep = math.ceil(args.learn_fraction * len(learn))
        sub = np.sort(np.random.default_rng(4321).permutation(len(learn))[:keep])
        learn, learn_gt = learn[sub], learn_gt[sub]
    m, k = learn_gt.shape
    s0 = time.perf_counter()
    home = P.home(ds.base, centroids)
    kmeans["home_seconds"] = time.perf_counter() - s0
    routes = ivf.route(ds.test, centroids, ds.metric, t)
    log(f"clustered; the greedy uses {m:,} learning queries, starting from "
        + ("vanilla IVF" if warm else "an empty index"))

    # sizes: vanilla IVF and every grid size above it, or for a cold start
    # every grid size; ablations on a coarser grid up to 3
    sizes = SIZES[SIZES >= 1] if warm else SIZES
    if ablation:
        sizes = sizes[(sizes > 3) | (np.round(sizes * 100) % 10 == 0)]
    first = n if warm else 0          # entries before the first copy

    runs, solves, orders = [], [], {}
    for ell_train in ELL_TRAIN:
        s0 = time.perf_counter()
        learn_routes = ivf.route(learn, centroids, ds.metric, ell_train)
        s1 = time.perf_counter()
        points, lists, new, n_demand = qa.greedy(home if warm else None,
                                                 learn_routes, learn_gt, t)
        orders[ell_train] = points, lists
        covered = np.concatenate([[0], np.cumsum(new)])
        solves.append(dict(ell_train=ell_train, route_seconds=s1 - s0,
                           seconds=time.perf_counter() - s1,
                           n_demand=int(n_demand), copies=len(points),
                           full_size=(first + len(points)) / n))
        log(f"ell_train={ell_train}: {n_demand:,} demand pairs, greedy ordered "
            f"{len(points):,} copies ({solves[-1]['full_size']:.2f} entries per "
            f"vector at full coverage) in {solves[-1]['seconds']:.1f}s")
        # round down, so that the prefix of each size is within that size cap
        counts = {int(np.floor(size * n + 1e-6)) - first for size in sizes}
        counts = sorted(s for s in counts if 0 <= s < len(points)
                        and (warm or s > 0)) + [len(points)]
        for s in counts:
            p = points[:s] if not warm else np.concatenate([np.arange(n), points[:s]])
            j = lists[:s] if not warm else np.concatenate([home, lists[:s]])
            rows = ivf.sweep(p, j, n, t, routes, ds.gt, first=ell_train)
            runs.append(dict(method="query-aware",
                             params=dict(ell_train=ell_train, copies=s),
                             entries_per_vector=(first + s) / n,
                             train_recall=1 - (n_demand - covered[s]) / (m * k),
                             **common.copies(points[:s], n, home=warm),
                             rows=rows))
        best = ivf.cheapest(runs, "query-aware", TARGET)
        log(f"  cheapest at recall {TARGET} so far: " + ("none reaches it" if best is None else
            f"size {best['size']:.2f} ell_train {best['params']['ell_train']} "
            f"ell {best['ell']} entries {best['entries']:,.0f}"))

    caps = [s for s in sizes if s <= max(r["entries_per_vector"] for r in runs) + 1]
    summary = {caps_key(cap): ivf.cheapest(runs, "query-aware", TARGET, cap)
               for cap in caps + [None]}
    curve = {caps_key(cap): {str(target): ivf.cheapest(runs, "query-aware", target, cap)
                             for target in TARGETS}
             for cap in CURVE_CAPS}

    # time every distinct pick with faiss, and check its exact recall against
    # the faiss search; the picks of one ell_train share a growing index
    picks = [b for b in summary.values() if b]
    picks += [b for c in curve.values() for b in c.values() if b]
    timed = {}
    for ell_train in ELL_TRAIN if not ablation else ():
        points, lists = orders[ell_train]
        mine = sorted({(b["params"]["copies"], b["ell"]) for b in picks
                       if b["params"]["ell_train"] == ell_train})
        s0 = time.perf_counter()
        index = ivf.faiss_index(ds.base, centroids, ds.metric,
                                np.arange(n) if warm else points[:0],
                                home if warm else lists[:0])
        add, stored = time.perf_counter() - s0, 0
        for s, ell in mine:
            nbytes = common.index_bytes(first + s, d, t)
            if nbytes > common.MAX_INDEX_GB * 2 ** 30:
                log(f"not timed: ell_train {ell_train} copies {s:,} and more, "
                    f"{nbytes / 2 ** 30:.0f} GB")
                break
            s0 = time.perf_counter()
            ivf.add(index, ds.base, points[stored:s], lists[stored:s])
            add, stored = add + time.perf_counter() - s0, s
            timed[ell_train, s, ell] = dict(common.time_pick(index, ds, ell),
                                            index_bytes=nbytes, add_seconds=add)
            log(f"timed ell_train {ell_train} size {(first + s) / n:.2f} ell "
                f"{ell}: faiss recall {timed[ell_train, s, ell]['faiss_recall']:.4f} "
                f"{timed[ell_train, s, ell]['latency_ms']:.3f} ms/query")
        del index
    for b in picks:
        b.update(timed.get((b["params"]["ell_train"], b["params"]["copies"], b["ell"]), {}))

    print(f"\ncheapest query-aware configuration reaching recall@100 >= {TARGET}")
    for cap in [c for c in caps if round(c * 100) % 50 == 0] + [None]:
        b = summary[caps_key(cap)]
        print(f"  size <= {caps_key(cap)}: " + ("--" if b is None else
              f"size {b['size']:.2f} ell_train {b['params']['ell_train']} "
              f"ell {b['ell']:4d} recall {b['recall']:.4f} entries "
              f"{b['entries']:9,.0f} ({b['distinct']:,.0f} distinct) "
              + (f"{b['latency_ms']:.3f} ms" if "latency_ms" in b else "")))

    name = "query_aware" + ("" if warm else "_cold") + (
        f"_learn{round(100 * args.learn_fraction)}" if ablation else "")
    os.makedirs(os.path.join(args.out, ds.name), exist_ok=True)
    path = os.path.join(args.out, ds.name, name + ".json")
    with open(path, "w") as f:
        json.dump(dict(dataset=ds.name, n=n, d=d, metric=ds.metric, t=t,
                       n_test=len(ds.test), n_learn=m, k=k, target=TARGET,
                       targets=TARGETS, start=args.start,
                       learn_fraction=args.learn_fraction,
                       ell_train=ELL_TRAIN, sizes=[float(s) for s in sizes],
                       kmeans=kmeans, solves=solves, runs=runs, summary=summary,
                       curve=curve, **common.environment(),
                       seconds=log.seconds()), f, indent=1)
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
