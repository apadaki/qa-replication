"""Query-agnostic placements against vanilla IVF on one VIBE dataset.

    OMP_NUM_THREADS=32 NUMBA_NUM_THREADS=32 python -m scripts.baselines llama-128-ip

Every placement shares the paper's clustering (t = floor(sqrt(n)) lists, L2
k-means on the base vectors, or on learning queries with --centroids learn or
learn-split) and probe rule (a query scans its ell best lists), so only where
the copies go differs. Each placement is scored exactly at every ell (see
ivf.sweep). For each size cap (1.5, 2, 3 entries per vector, or none) and
each method, the cheapest configuration reaching recall TARGET is picked, and
under caps 3 and none also the cheapest reaching each of TARGETS (the
recall-latency curves). Every pick is built as a faiss index, timed and
checked against the exact recall, unless the index would exceed
MAX_INDEX_GB. Writes results/<dataset>/baselines.json.
"""
import argparse
import json
import os
import time

import numpy as np

from qarep import ivf, placements as P
from scripts import common
from scripts.common import TARGET, TARGETS, CURVE_CAPS, caps_key

MAX_SIZE = 3.0                       # the size cap of the main comparison
CAPS = [1.5, 2.0, 3.0, None]
TOP_R = [2, 4, 8, 16, 32]
LAMS = [0.5, 1.0, 1.5, 2.0]
EPS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 10]
METHODS = ["ivf", "top-r", "soar", "closure", "spann", "rairs"]


def grid(base, centroids, cand):
    """Every configuration, as (method, params, (points, lists))."""
    yield "ivf", {}, P.top_r(cand, 1)
    for r in TOP_R:
        yield "top-r", {"r": r}, P.top_r(cand, r)
    for lam, placement in zip(LAMS, P.soar(base, centroids, cand.ids[:, 0], LAMS)):
        yield "soar", {"lam": lam}, placement
    for method in ("closure", "spann"):
        for eps in EPS:
            yield method, {"eps": eps}, P.spann(cand, centroids, eps,
                                                rng=method == "spann")
    for strict in (False, True):
        yield "rairs", {"strict": strict}, P.rairs(cand, strict=strict)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--out", default="results")
    ap.add_argument("--centroids", choices=list(common.CENTROIDS), default="base",
                    help="what k-means runs on: " + "; ".join(
                        f"{k}: {v}" for k, v in common.CENTROIDS.items()))
    args = ap.parse_args()
    log = common.Log()

    ds, t, centroids, _, _, kmeans = common.setup(args.dataset, args.centroids, log)
    n, d = ds.base.shape
    s0 = time.perf_counter()
    cand = P.candidates(ds.base, centroids)
    kmeans["candidates_seconds"] = time.perf_counter() - s0
    routes = ivf.route(ds.test, centroids, ds.metric, t)
    log("clustered")

    # Every placement is kept (as int32) until the picks are timed: SOAR's are
    # slow to recompute on the largest datasets.
    runs, kept = [], {}
    configs = grid(ds.base, centroids, cand)
    while True:
        s0 = time.perf_counter()
        try:
            method, params, (points, lists) = next(configs)
        except StopIteration:
            break
        # SOAR computes all its lambdas in one pass, which is charged to the first
        seconds = time.perf_counter() - s0
        rows = ivf.sweep(points, lists, n, t, routes, ds.gt)
        size = len(points) / n
        kept[method, str(params)] = points.astype(np.int32), lists.astype(np.int32)
        runs.append(dict(method=method, params=params, entries_per_vector=size,
                         placement_seconds=seconds,
                         max_list=int(np.bincount(lists, minlength=t).max()),
                         **common.copies(points, n, home=False), rows=rows))
        last = rows[-1]
        log(f"{method:8s} {str(params):18s} {size:5.2f} copies/vector, "
            f"ell={last['ell']:4d}: recall {last['recall']:.4f} "
            f"entries {last['entries']:10,.0f} distinct {last['distinct']:10,.0f}")
    del cand

    summary = {cost: {caps_key(cap): {m: ivf.cheapest(runs, m, TARGET, cap, cost)
                                      for m in METHODS}
                      for cap in CAPS}
               for cost in ("entries", "distinct")}
    curve = {caps_key(cap): {str(target): {m: ivf.cheapest(runs, m, target, cap)
                                           for m in METHODS}
                             for target in TARGETS}
             for cap in CURVE_CAPS}

    # time every pick by entries scanned; picks of one placement share an index
    picks = [b for b in summary["entries"].values() for b in b.values() if b]
    picks += [b for c in curve.values() for b in c.values() for b in b.values() if b]
    by_placement = {}
    for b in picks:
        by_placement.setdefault((b["method"], str(b["params"])), set()).add(b["ell"])
    timed = {}
    for (m, params), ells in by_placement.items():
        points, lists = kept[m, params]
        nbytes = common.index_bytes(len(points), d, t)
        if nbytes > common.MAX_INDEX_GB * 2 ** 30:
            log(f"not timed: {m} {params}, {nbytes / 2 ** 30:.0f} GB")
            continue
        s0 = time.perf_counter()
        index = ivf.faiss_index(ds.base, centroids, ds.metric, points, lists)
        add = time.perf_counter() - s0
        for ell in sorted(ells):
            timed[m, params, ell] = dict(common.time_pick(index, ds, ell),
                                         index_bytes=nbytes, add_seconds=add)
            log(f"timed {m:8s} {params:18s} ell {ell:4d}: faiss recall "
                f"{timed[m, params, ell]['faiss_recall']:.4f} "
                f"{timed[m, params, ell]['latency_ms']:.3f} ms/query")
        del index
    for b in picks:
        b.update(timed.get((b["method"], str(b["params"]), b["ell"]), {}))

    print(f"\ncheapest configuration reaching recall@100 >= {TARGET}, "
          "by entries scanned (distinct vectors in brackets); size = entries per vector")
    for cap in CAPS:
        print(f"  size cap {cap or 'none'}:")
        for m in METHODS:
            b = summary["entries"][caps_key(cap)][m]
            print(f"    {m:8s} " + ("--" if b is None else
                  f"{str(b['params']):18s} size {b['size']:5.2f} ell {b['ell']:4d} "
                  f"recall {b['recall']:.4f} entries {b['entries']:10,.0f} "
                  f"({b['distinct']:,.0f}) " + (f"{b['latency_ms']:.3f} ms"
                                                if "latency_ms" in b else "not timed")))

    os.makedirs(os.path.join(args.out, ds.name), exist_ok=True)
    path = os.path.join(args.out, ds.name, "baselines.json")
    with open(path, "w") as f:
        json.dump(dict(dataset=ds.name, n=n, d=d, metric=ds.metric, t=t,
                       n_test=len(ds.test), k=ds.gt.shape[1], target=TARGET,
                       targets=TARGETS, max_size=MAX_SIZE, caps=CAPS,
                       kmeans=kmeans, runs=runs, summary=summary, curve=curve,
                       # each method's timed pick under MAX_SIZE, as in format 1
                       timed={m: b for m, b in summary["entries"][caps_key(MAX_SIZE)].items()
                              if b and "latency_ms" in b},
                       **common.environment(), seconds=log.seconds()), f, indent=1)
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
