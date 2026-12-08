"""IVF with an arbitrary placement: clustering, routing and exact evaluation.

A placement stores each base vector in one or more lists. It is given as two
arrays (points, lists): entry e stores vector points[e] in list lists[e].
"""
import math
import time

import faiss
import numba
import numpy as np
from faiss.contrib.ivf_tools import add_preassigned


def n_lists(n):
    """The paper's number of lists, t = floor(sqrt(n))."""
    return math.isqrt(n)


def kmeans(base, t, seed=1234, niter=20):
    """L2 k-means centroids, as in the paper (faiss trains on 256 * t points)."""
    km = faiss.Kmeans(base.shape[1], t, niter=niter, seed=seed)
    km.train(base)
    return km.centroids


def _faiss_metric(metric):
    return faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2


def route(queries, centroids, metric, ell):
    """The ell lists each query probes, best first: by inner product on "ip"
    data, otherwise by L2."""
    return faiss.knn(queries, centroids, ell, metric=_faiss_metric(metric))[1]


def inverted_lists(points, lists, t):
    """CSR inverted lists: list j holds the vectors ids[ptr[j]:ptr[j + 1]]."""
    ptr = np.zeros(t + 1, np.int64)
    np.cumsum(np.bincount(lists, minlength=t), out=ptr[1:])
    return ptr, points[np.argsort(lists, kind="stable")]


def evaluate(points, lists, n, t, routes, gt, ells):
    """Recall@k and scan cost of a placement at each probe count in ells.

    A query that probes ell lists finds a true neighbour if and only if the
    neighbour is stored in one of them, so recall is exact here: it is what an
    exact scan of the probed lists, keeping each vector once, returns (up to
    distance ties). Returns the mean over queries, per ell, of
      recall    the fraction of the k true neighbours found,
      entries   the list entries scanned, every copy counted,
      distinct  the distinct vectors scanned.
    """
    return _evaluate(*inverted_lists(points, lists, t), n, routes, gt, ells)


def _evaluate(ptr, ids, n, routes, gt, ells):
    ells = np.asarray(ells, np.int64)
    assert np.all(np.diff(ells) > 0) and ells[-1] <= routes.shape[1]
    found, entries, distinct = _scan(ptr, ids, n, routes, gt, ells)
    return dict(recall=found.mean(0) / gt.shape[1],
                entries=entries.mean(0), distinct=distinct.mean(0))


def sweep(points, lists, n, t, routes, gt, first=1, stop_recall=0.995):
    """Evaluate a placement at ell = first, first + 1, ..., routes.shape[1],
    as rows {ell, recall, entries, distinct}. Stops after the first ell that
    reaches stop_recall or scans more than n entries per query, as in the
    paper. The ells are scanned in doubling blocks, so the cost follows where
    the sweep stops rather than routes.shape[1]."""
    ptr, ids = inverted_lists(points, lists, t)
    hi = min(max(64, first), routes.shape[1])
    while True:
        ells = np.arange(first, hi + 1)
        out = _evaluate(ptr, ids, n, routes, gt, ells)
        rows = []
        for i, ell in enumerate(ells):
            rows.append(dict(ell=int(ell), **{k: float(v[i]) for k, v in out.items()}))
            if out["recall"][i] >= stop_recall or out["entries"][i] > n:
                return rows
        if hi == routes.shape[1]:
            return rows
        hi = min(2 * hi, routes.shape[1])


def cheapest(runs, method, target, cap=None, cost="entries"):
    """The row of `method` with the lowest `cost` that reaches recall `target`,
    over runs storing at most `cap` entries per vector (any number if cap is
    None), or None. A run is a dict with keys method, params,
    entries_per_vector and rows (from sweep)."""
    best = None
    for run in runs:
        if run["method"] != method or (cap is not None and
                                       run["entries_per_vector"] > cap + 1e-9):
            continue
        for row in run["rows"]:
            if row["recall"] >= target and (best is None or row[cost] < best[cost]):
                best = dict(method=method, params=run["params"],
                            size=run["entries_per_vector"], **row)
    return best


@numba.njit(parallel=True)
def _scan(ptr, ids, n, routes, gt, ells):
    nq, ng = routes.shape[0], len(ells)
    found = np.zeros((nq, ng), np.int64)
    entries = np.zeros((nq, ng), np.int64)
    distinct = np.zeros((nq, ng), np.int64)
    for q in numba.prange(nq):
        seen = np.zeros(n, np.bool_)
        e = u = g = 0
        for r in range(ells[-1]):
            j = routes[q, r]
            for i in range(ptr[j], ptr[j + 1]):
                if not seen[ids[i]]:
                    seen[ids[i]] = True
                    u += 1
            e += ptr[j + 1] - ptr[j]
            if r + 1 == ells[g]:
                for p in gt[q]:
                    if seen[p]:
                        found[q, g] += 1
                entries[q, g], distinct[q, g] = e, u
                g += 1
    return found, entries, distinct


def faiss_index(base, centroids, metric, points, lists):
    """A faiss IndexIVFFlat that stores the placement, one entry per copy,
    each list in placement order. Filled list by list, which stores the same
    index as add() but about twice as fast."""
    d, t = base.shape[1], len(centroids)
    quantizer = faiss.IndexFlat(d, _faiss_metric(metric))
    quantizer.add(centroids)
    index = faiss.IndexIVFFlat(quantizer, d, t, _faiss_metric(metric))
    ptr, ids = inverted_lists(points, lists, t)
    ids = np.ascontiguousarray(ids, np.int64)
    for j in np.flatnonzero(np.diff(ptr)):
        s, e = ptr[j], ptr[j + 1]
        codes = np.ascontiguousarray(base[ids[s:e]], np.float32)
        index.invlists.add_entries(int(j), int(e - s), faiss.swig_ptr(ids[s:e]),
                                   faiss.swig_ptr(codes.view(np.uint8)))
    index.ntotal = len(points)
    return index


def add(index, base, points, lists, chunk=1 << 20):
    """Append the entries (points, lists) to a faiss IVF index."""
    for s in range(0, len(points), chunk):
        # add_preassigned keeps only a raw pointer to ids, so the int64 copies
        # must outlive the call: hold them here
        ids = np.ascontiguousarray(points[s:s + chunk], np.int64)
        assign = np.ascontiguousarray(lists[s:s + chunk], np.int64)
        add_preassigned(index, base[ids], assign, ids=ids)


def _params(ell):
    # keep each vector once in the result (needs the qa-ivf faiss fork)
    return faiss.SearchParametersIVF(nprobe=ell, skip_duplicate_ids=True)


def faiss_recall(index, queries, gt, ell):
    """Recall@k of a real faiss search that probes ell lists."""
    _, found = index.search(queries, gt.shape[1], params=_params(ell))
    return np.mean([np.isin(g, f).mean() for f, g in zip(found, gt)])


def latency(index, queries, ell, k=100, n_queries=200, warmup=50, repeats=3):
    """Seconds per query of a faiss search probing ell lists, as in the paper:
    one thread, one query per call, the first n_queries test queries after
    warmup untimed ones, and the median over repeats of the mean per query."""
    params, threads = _params(ell), faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        for i in range(warmup):
            index.search(queries[i:i + 1], k, params=params)
        means = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for i in range(n_queries):
                index.search(queries[i:i + 1], k, params=params)
            means.append((time.perf_counter() - t0) / n_queries)
    finally:
        faiss.omp_set_num_threads(threads)
    return float(np.median(means))


def query_times(index, queries, ell, k=100, warmup=50):
    """Seconds of each query's faiss search probing ell lists, on one thread
    with one query per call, after warmup untimed searches of the first
    queries. Only the search call is timed."""
    params, threads = _params(ell), faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        for i in range(warmup):
            index.search(queries[i:i + 1], k, params=params)
        out = np.empty(len(queries))
        for i in range(len(queries)):
            q = queries[i:i + 1]
            t0 = time.perf_counter()
            index.search(q, k, params=params)
            out[i] = time.perf_counter() - t0
    finally:
        faiss.omp_set_num_threads(threads)
    return out
