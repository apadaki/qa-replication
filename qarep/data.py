"""Load a VIBE dataset (https://vector-index-bench.github.io)."""
import math
import os
from dataclasses import dataclass

import h5py
import numpy as np

VIBE_DIR = os.environ.get("VIBE_DIR", "/mnt/data/ivf_proj/data/vibe/iclr-2027")


@dataclass
class Dataset:
    name: str
    metric: str        # "ip" or "l2": how queries rank lists and vectors
    base: np.ndarray   # (n, d) float32, the indexed vectors
    test: np.ndarray   # (nq, d) float32, the test queries
    gt: np.ndarray     # (nq, k) int64, ids of each test query's k nearest
    learn: np.ndarray = None      # (m, d) float32, the learning queries
    learn_gt: np.ndarray = None   # (m, k) int64, their k nearest


def load(name, k=100, learn=False):
    """Cosine data is scaled to unit length and searched by L2, which ranks
    neighbours identically. With learn, also load the learning queries: a
    VIBE query log, or a random 20% of the base vectors whose neighbours
    exclude themselves (see data/vibe/iclr-2027/LEARN_SPLITS.md)."""
    with h5py.File(os.path.join(VIBE_DIR, name + ".hdf5"), "r") as f:
        distance = f.attrs["distance"]
        if distance not in ("ip", "cosine", "normalized", "euclidean"):
            raise ValueError(f"{name}: unknown distance {distance!r}")
        read = lambda key: np.ascontiguousarray(f[key][:], dtype=np.float32)
        ds = Dataset(name, "ip" if distance == "ip" else "l2", read("train"),
                     read("test"), f["neighbors"][:, :k].astype(np.int64))
        if learn:
            ds.learn = read("learn")
            ds.learn_gt = f["learn_neighbors"][:, :k].astype(np.int64)
    if distance == "cosine":
        ds.base, ds.test = _unit(ds.base), _unit(ds.test)
        if learn:
            ds.learn = _unit(ds.learn)
    return ds


def _unit(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms > 0, norms, 1)


def learn_split(m, t, seed=1234):
    """Split m learning queries into two disjoint random sets: one to fit
    k-means on, the other for the greedy. The first holds 10% of the queries,
    raised to 39 per list (below which faiss warns that k-means has too few
    points) but at most half. Returns the two sorted index arrays."""
    size = min(max(math.ceil(0.1 * m), 39 * t), m // 2)
    perm = np.random.default_rng(seed).permutation(m)
    return np.sort(perm[:size]), np.sort(perm[size:])
