"""What the experiment scripts share: loading and clustering, the recall
targets, and timing a faiss index."""
import os
import time

import faiss
import numba
import numpy as np

from qarep import data, ivf

# Format of the result files: 2 added no size cap, cold start and the recall
# targets; 3 takes the home list as the baselines do and rounds each size's
# copies down. run_all.sh redoes a file older than its step needs.
FORMAT = 3
TARGET = 0.9            # recall@100 of the main comparison
TARGETS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99)  # recall-latency curves
CURVE_CAPS = (3.0, None)          # size caps of the recall-latency curves
MAX_INDEX_GB = float(os.environ.get("MAX_INDEX_GB", 256))  # larger: not timed
CENTROIDS = {
    "base": "k-means on the base vectors",
    "learn": "k-means on the learning queries",
    "learn-split": "k-means on a part of the learning queries (data.learn_split); "
                   "the greedy uses the rest",
}


class Log:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __call__(self, msg):
        print(f"[{time.perf_counter() - self.t0:7.1f}s] {msg}", flush=True)

    def seconds(self):
        return time.perf_counter() - self.t0


def setup(name, centroids, log):
    """Load a dataset and cluster it as `centroids` (a key of CENTROIDS) says.

    Returns (ds, t, centroids, learn, learn_gt, info): learn and learn_gt are
    the learning queries the greedy may use (all of them, or with
    learn-split those k-means did not see; None for base without the
    learning set), and info describes the clustering and its timings.
    """
    s0 = time.perf_counter()
    ds = data.load(name, learn=True)
    (n, d), t = ds.base.shape, ivf.n_lists(len(ds.base))
    load_s = time.perf_counter() - s0
    learn, learn_gt = ds.learn, ds.learn_gt
    train = {"base": ds.base, "learn": ds.learn}.get(centroids)
    if centroids == "learn-split":
        fit, rest = data.learn_split(len(ds.learn), t)
        train, learn, learn_gt = ds.learn[fit], ds.learn[rest], ds.learn_gt[rest]
    log(f"{ds.name}: n={n:,} d={d} metric={ds.metric} t={t} test queries="
        f"{len(ds.test)} learning queries={len(ds.learn):,}, k-means on "
        f"{len(train):,} {'base vectors' if centroids == 'base' else 'learning queries'}")
    s0 = time.perf_counter()
    c = ivf.kmeans(train, t)
    info = dict(trained_on=centroids, n_train=len(train), niter=20, seed=1234,
                load_seconds=load_s, kmeans_seconds=time.perf_counter() - s0)
    return ds, t, c, learn, learn_gt, info


def index_bytes(entries, d, t):
    """Bytes of an IndexIVFFlat: each entry a float32 vector and an int64 id,
    plus the centroids."""
    return int(entries * (4 * d + 8) + t * d * 4)


def copies(points, n, home=True):
    """Median and largest number of entries per vector, counting the home
    entry if home; and, without it, the share of vectors stored at all."""
    c = np.bincount(points, minlength=n) + (1 if home else 0)
    return dict(copies_median=float(np.median(c)), copies_max=int(c.max()),
                stored=float(np.mean(c > 0)))


def time_pick(index, ds, ell):
    """Search the test queries with faiss at ell probes: exact-search recall
    as a check, and single-thread latency."""
    got = ivf.faiss_recall(index, ds.test, ds.gt, ell)
    seconds = ivf.latency(index, ds.test, ell)
    return dict(faiss_recall=float(got), latency_ms=1e3 * seconds)


def environment():
    return dict(format=FORMAT, faiss=faiss.__version__,
                omp_threads=faiss.omp_get_max_threads(),
                numba_threads=numba.get_num_threads())


def thin(rows, step=0.005):
    """Of rows sorted by cost, the ones that reach a higher recall than every
    cheaper row, thinned to steps of recall: a row is kept if it is at least
    step above the last kept, is the first to reach a recall target, or is
    the highest recall reached."""
    if not rows:
        return []
    top, targets = max(r["recall"] for r in rows), sorted(TARGETS)
    out, last, t = [], -1.0, 0
    for r in rows:
        v = r["recall"]
        if v <= last:
            continue
        first = t < len(targets) and v >= targets[t]
        if v >= last + step or first or v == top:
            out.append(r)
            last = v
            while t < len(targets) and last >= targets[t]:
                t += 1
    return out


def caps_key(cap):
    return "none" if cap is None else f"{cap:.2f}"
