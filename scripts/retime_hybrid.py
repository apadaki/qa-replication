"""Time IVF with a popular set (scripts/hybrid.py) in the same rounds as the
configurations behind the headline ratio, with the protocol of
scripts/retime.py.

    OMP_NUM_THREADS=16 python -m scripts.retime_hybrid place llama-128-ip
    python -m scripts.retime_hybrid time llama-128-ip --cpu 96

Scope: base-vector centroids at recall@100 >= --target, on datasets where
some mass's cheapest point reaching the target has a popular set (elsewhere
IVF with a popular set is vanilla IVF, which scripts/retime.py timed).

place  for each mass, takes the cheapest (R, ell) of
       results/<dataset>/hybrid.json reaching the target, rebuilds its
       popular set with the centroids scripts/retime.py saved, checks its
       exact recall and candidates against the recorded ones, and saves it
       under --work (masses with the same set and ell share a
       configuration). Beside these the manifest lists, from retime's
       manifest for the target: vanilla IVF, query-aware IVF under caps 2
       and 3, and every baseline of at most cap entries per vector whose
       re-timed latency was within SLACK of the fastest such baseline, for
       cap 2 and 3; and vanilla IVF searched as IVF with a popular set of
       R = 0, which measures the cost of that search path.
time   times them as scripts/retime.py time does (same rounds, warmup, one
       query per call on one pinned CPU, sibling holder and records). The
       popular set is the last list of an IndexIVFFlat of t + 1 lists. A
       query finds its ell nearest lists with a flat index of the t
       centroids, and one faiss call scans the popular set and then these
       lists (search_preassigned, with retime's search parameters); both
       calls are timed. Writes results/<dataset>/retime_hybrid.json and .npz
       (retime_hybrid_<target> for a target other than 0.9), whose
       configurations have the fields of retime.json.
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import time

import faiss
import numpy as np

from qarep import data, ivf, placements as P
from scripts import common, hybrid, retime

CAPS = ("2.00", "3.00")     # the size caps of the headline ratio
SLACK = 0.1                 # baselines timed: within 10% of the fastest under a cap
WORK = "/mnt/data/ivf_proj/qa-replication-run/retime-hybrid"


def exact(popular, home, routes, gt, t):
    """Recall and mean candidates when every query scans the popular set and
    its routed lists, which hold every other vector."""
    moved = np.zeros(len(home), bool)
    moved[popular] = True
    found = moved[gt] | (home[gt][:, :, None] == routes[:, None, :]).any(2)
    sizes = np.bincount(home[~moved], minlength=t)
    return found.mean(), len(popular) + sizes[routes].sum(1).mean()


def place(args, log):
    folder = os.path.join(args.out, args.dataset)
    name = args.dataset + retime.suffix(args.target)
    rwork, work = os.path.join(args.retime_work, name), os.path.join(args.work, name)
    run = json.load(open(os.path.join(folder, "hybrid.json")))
    points = {m: x for m, v in run["masses"].items()
              if (x := next((x for x in v["frontier"] if x["recall"] >= args.target), None))
              and x["R"] > 0}
    if not points:
        log(f"{args.dataset}: no popular set at recall {args.target}, nothing to time")
        return
    ds = data.load(args.dataset, learn=True)
    centroids = np.load(os.path.join(rwork, "centroids.npy"))
    t = len(centroids)
    home = P.home(ds.base, centroids)
    mass = hybrid.masses(home, ds.learn, ds.learn_gt, centroids, ds.metric)
    os.makedirs(work, exist_ok=True)
    np.save(os.path.join(work, "home.npy"), home)

    rman = json.load(open(os.path.join(rwork, "manifest.json")))["configs"]
    ivf_c = next(c for c in rman if c["method"] == "ivf")
    todo, seen = [], {}
    for m, x in points.items():
        pop = hybrid.popular(mass[m], x["R"])
        routes = (ivf.route(ds.test, centroids, ds.metric, x["ell"]) if x["ell"]
                  else np.zeros((len(ds.test), 0), np.int64))
        recall, cand = exact(pop, home, routes, ds.gt, t)
        assert abs(recall - x["recall"]) < 1e-9, (m, recall, x)
        assert abs(cand - x["candidates"]) < 1e-6 * cand, (m, cand, x)
        digest = hashlib.sha256(np.sort(pop).tobytes()).hexdigest() + f" {x['ell']}"
        if digest in seen:
            seen[digest]["masses"].append(m)
            continue
        np.save(os.path.join(work, f"popular-{m}.npy"), pop)
        seen[digest] = dict(key=f"hybrid mass={m} R={x['R']} ell={x['ell']}", kind="popular",
                            file=f"popular-{m}.npy", method="hybrid",
                            params=dict(mass=m, R=x["R"]), masses=[m], caps=ivf_c["caps"],
                            size=1.0, ell=x["ell"], recall=x["recall"],
                            candidates=x["candidates"],
                            recorded=dict(latency_ms=None, faiss_recall=None))
        log(f"{m}: R {x['R']:,}, ell {x['ell']}: recall {recall:.5f}, {cand:,.1f} candidates "
            f"(as recorded)")
    todo += seen.values()
    todo.append(dict(ivf_c, key=f"hybrid R=0 ell={ivf_c['ell']}", kind="popular", file=None,
                     method="hybrid", params=dict(mass=None, R=0), masses=[]))

    timed = {c["key"]: c for c in json.load(open(os.path.join(
        folder, f"retime{retime.suffix(args.target)}.json")))["configs"]}
    keep = {c["key"] for c in rman if c["method"] == "ivf"
            or (c["method"] == "query-aware" and set(c["caps"]) & set(CAPS))}
    for cap in CAPS:
        base = [timed[c["key"]] for c in rman
                if c["method"] != "query-aware" and c["size"] <= float(cap) + 1e-9]
        best = min(b["latency_ms"] for b in base)
        keep |= {b["key"] for b in base if b["latency_ms"] <= (1 + SLACK) * best}
    todo += [dict(c, kind="placement", file=os.path.join(rwork, c["file"]))
             for c in rman if c["key"] in keep]
    with open(os.path.join(work, "manifest.json"), "w") as f:
        json.dump(dict(dataset=args.dataset, target=args.target,
                       centroids=os.path.join(rwork, "centroids.npy"), configs=todo), f, indent=1)
    log(f"wrote {work}/manifest.json: " + "; ".join(c["key"] for c in todo))


class PopularSearch:
    """One query at a time on an IndexIVFFlat whose last list is the popular
    set: the ell nearest of the other lists from a flat index of their
    centroids, then one faiss scan of the popular set and these lists."""

    def __init__(self, index, quantizer, ell, k):
        self.index, self.quantizer, self.ell, self.k = index, quantizer, ell, k
        self.params = ivf._params(ell + 1)
        self.lists = np.full((1, ell + 1), index.nlist - 1, np.int64)
        self.dis = np.zeros((1, ell + 1), np.float32)
        self.D, self.I = np.empty((1, k), np.float32), np.empty((1, k), np.int64)

    def search(self, q):
        ptr = faiss.swig_ptr
        if self.ell:
            self.quantizer.search_c(1, ptr(q), self.ell, ptr(self.dis[0, 1:]),
                                    ptr(self.lists[0, 1:]))
        self.index.search_preassigned_c(1, ptr(q), self.k, ptr(self.lists), ptr(self.dis),
                                        ptr(self.D), ptr(self.I), False, self.params)
        return self.I

    def times(self, queries, warmup):
        for i in range(warmup):
            self.search(queries[i:i + 1])
        out = np.empty(len(queries))
        for i in range(len(queries)):
            q = queries[i:i + 1]
            t0 = time.perf_counter()
            self.search(q)
            out[i] = time.perf_counter() - t0
        return out

    def recall(self, queries, gt):
        return np.mean([np.isin(g, self.search(queries[i:i + 1])[0]).mean()
                        for i, g in enumerate(gt)])


def time_configs(args, log):
    os.sched_setaffinity(0, {args.cpu})
    faiss.omp_set_num_threads(1)
    work = os.path.join(args.work, args.dataset + retime.suffix(args.target))
    man = json.load(open(os.path.join(work, "manifest.json")))
    todo = man["configs"]
    ds = data.load(args.dataset)
    (n, d), k = ds.base.shape, ds.gt.shape[1]
    test = np.ascontiguousarray(ds.test, np.float32)
    centroids = np.load(man["centroids"])
    t = len(centroids)
    home = np.load(os.path.join(work, "home.npy"))
    quantizer = faiss.IndexFlat(d, ivf._faiss_metric(ds.metric))
    quantizer.add(centroids)
    with_set = np.vstack([centroids, np.zeros((1, d), np.float32)])     # list t: the popular set
    siblings = {args.cpu} | {int(c) for c in (retime._read(
        f"/sys/devices/system/cpu/cpu{args.cpu}/topology/thread_siblings_list") or "")
        .replace("-", ",").split(",") if c}
    env = dict(retime.environment(args.cpu), started=datetime.datetime.now(
        datetime.timezone.utc).isoformat(timespec="seconds"))
    log(f"{ds.name}: {len(todo)} configurations on CPU {args.cpu}, {args.rounds} rounds")
    cache, builds = {}, {c["key"]: [] for c in todo}

    def index_of(c):
        """The configuration's faiss index, built unless still cached (least
        recently used evicted first)."""
        f = c["file"] if c["kind"] == "placement" else c["key"]
        if f in cache:
            cache[f] = cache.pop(f)
            return cache[f][0]
        need = common.index_bytes(n if c["kind"] == "popular" else c["entries"], d, t + 1)
        while cache and sum(b for _, b in cache.values()) + need > args.cache_gb * 2 ** 30:
            cache.pop(next(iter(cache)))
        s0 = time.perf_counter()
        if c["kind"] == "placement":
            z = np.load(c["file"])
            cache[f] = ivf.faiss_index(ds.base, centroids, ds.metric, z["points"], z["lists"]), need
        else:
            lists = home.copy()
            if c["file"]:
                lists[np.load(os.path.join(work, c["file"]))] = t
            cache[f] = ivf.faiss_index(ds.base, with_set, ds.metric, np.arange(n), lists), need
        builds[c["key"]].append(time.perf_counter() - s0)
        return cache[f][0]

    def timer(c, index):
        """(per-query seconds, faiss recall) of a configuration."""
        if c["kind"] == "placement":
            return (lambda: ivf.query_times(index, test, c["ell"], k, args.warmup),
                    lambda: ivf.faiss_recall(index, test, ds.gt, c["ell"]))
        s = PopularSearch(index, quantizer, c["ell"], k)
        return lambda: s.times(test, args.warmup), lambda: s.recall(test, ds.gt)

    sib_cpu = min(siblings - {args.cpu}, default=None)
    holder = None
    if args.hold_sibling and sib_cpu is not None:
        holder = subprocess.Popen(["taskset", "-c", str(sib_cpu), args.hold_sibling])
        env["sibling_held"] = dict(cpu=sib_cpu, program=args.hold_sibling)
    held = lambda: retime._cpu_seconds(holder.pid) if holder else 0.0
    faiss_recall = {}
    rng = np.random.default_rng(args.seed)
    times = np.zeros((len(todo), args.rounds, len(test)), np.float32)
    # per visit: the share of its wall time that other processes ran on the
    # CPU, and on its sibling (not counting the holder)
    other, sibling = np.zeros((2, len(todo), args.rounds))
    rounds = []
    try:
        for r in range(args.rounds):
            order = rng.permutation(len(todo))
            busy0, cpu0, wall0 = retime._busy(siblings), time.process_time(), time.perf_counter()
            load0 = os.getloadavg()
            for i in order:
                c = todo[i]
                run_times, run_recall = timer(c, index_of(c))
                if c["key"] not in faiss_recall:      # checked on the first visit
                    faiss_recall[c["key"]] = float(run_recall())
                b0, p0, h0, w0 = (retime._busy(siblings), time.process_time(), held(),
                                  time.perf_counter())
                times[i, r] = run_times()
                b1, p1, h1 = retime._busy(siblings), time.process_time(), held()
                w = time.perf_counter() - w0
                other[i, r] = max(0.0, b1[args.cpu] - b0[args.cpu] - (p1 - p0)) / w
                if sib_cpu is not None:
                    sibling[i, r] = max(0.0, b1[sib_cpu] - b0[sib_cpu] - (h1 - h0)) / w
            busy1, wall = retime._busy(siblings), time.perf_counter() - wall0
            rounds.append(dict(order=order.tolist(), seconds=wall,
                               process_cpu_seconds=time.process_time() - cpu0,
                               cpu_busy_seconds={c: busy1[c] - busy0[c] for c in sorted(siblings)},
                               loadavg_start=load0, loadavg_end=os.getloadavg()))
            log(f"round {r + 1}/{args.rounds}: {wall:.0f}s, load {os.getloadavg()[0]:.1f}, "
                f"others on the CPU {other[:, r].mean():.1%}, on its sibling "
                f"{sibling[:, r].mean():.1%} of the time")
    finally:
        if holder:
            holder.kill()

    out = []
    for i, c in enumerate(todo):
        means = 1e3 * times[i].mean(1)
        q = 1e3 * times[i].ravel()
        quiet = (other[i] < retime.QUIET) & (sibling[i] < retime.QUIET)
        out.append(dict({key: c[key] for key in ("key", "method", "params", "caps", "size", "ell",
                                                 "recall", "candidates", "recorded")},
                        masses=c.get("masses"), search="preassigned" if c["kind"] == "popular"
                        else "search", faiss_recall=faiss_recall[c["key"]],
                        latency_ms=float(np.median(means)), round_means_ms=means.tolist(),
                        quiet_rounds=int(quiet.sum()),
                        latency_quiet_ms=float(np.median(means[quiet])) if quiet.any() else None,
                        cpu_other_share=other[i].tolist(), sibling_other_share=sibling[i].tolist(),
                        query_ms=dict(zip(("p10", "p50", "p90", "p99"),
                                          np.percentile(q, [10, 50, 90, 99]).tolist())),
                        placement=c["file"], build_seconds=builds[c["key"]]))
        log(f"{c['key']}: {out[-1]['latency_ms']:.3f} ms (rounds {means.min():.3f}-"
            f"{means.max():.3f}), {c['candidates']:,.0f} candidates, faiss recall "
            f"{faiss_recall[c['key']]:.4f} (exact {c['recall']:.4f})")
    env["finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    folder = os.path.join(args.out, ds.name)
    name = "retime_hybrid" + retime.suffix(args.target)
    with open(os.path.join(folder, name + ".json"), "w") as f:
        json.dump(dict(dataset=ds.name, n=n, d=d, t=t, metric=ds.metric, n_test=len(test), k=k,
                       target=args.target, protocol=dict(
                           rounds=args.rounds, warmup=args.warmup, queries=len(test),
                           threads=1, one_query_per_call=True, cache_gb=args.cache_gb,
                           seed=args.seed, quiet=retime.QUIET, statistic="median over rounds "
                           "of the mean time per query"),
                       environment=env, rounds=rounds, configs=out), f, indent=1)
    np.savez_compressed(os.path.join(folder, name + ".npz"), seconds=times,
                        cpu_other_share=other, sibling_other_share=sibling,
                        keys=np.array([c["key"] for c in todo]))
    log(f"wrote {folder}/{name}.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["place", "time"])
    ap.add_argument("dataset")
    ap.add_argument("--target", type=float, default=0.9, help="recall@100 target")
    ap.add_argument("--out", default="results")
    ap.add_argument("--work", default=WORK, help="where popular sets are kept")
    ap.add_argument("--retime-work", default=retime.WORK, help="scripts/retime.py's --work")
    ap.add_argument("--cpu", type=int, help="the CPU to time on (time)")
    ap.add_argument("--rounds", type=int, default=retime.ROUNDS)
    ap.add_argument("--warmup", type=int, default=retime.WARMUP)
    ap.add_argument("--cache-gb", type=float, default=96)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--hold-sibling", metavar="PROGRAM",
                    help="run PROGRAM on the timing CPU's SMT sibling while timing")
    args = ap.parse_args()
    log = common.Log()
    if args.stage == "place":
        place(args, log)
    else:
        if args.cpu is None:
            ap.error("time needs --cpu")
        time_configs(args, log)


if __name__ == "__main__":
    main()
