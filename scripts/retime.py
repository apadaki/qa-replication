"""Re-time the configurations behind the headline latencies, with more repeats.

    OMP_NUM_THREADS=32 NUMBA_NUM_THREADS=32 python -m scripts.retime place llama-128-ip
    python -m scripts.retime time llama-128-ip --cpu 96

Scope: base-vector centroids at recall@100 >= --target (0.9 by default),
picked from the exact results of every configuration in
results/<dataset>/{baselines,query_aware}.json: each baseline's cheapest
setting of at most 3 entries per vector and query-aware IVF's cheapest
configuration under each size cap in CAPS.

place  rebuilds each configuration's placement with the original run's
       k-means, candidates, placement rules and greedy, checks that its exact
       recall and candidates at its ell equal the recorded ones, and saves
       the centroids and placements under --work (configurations with the
       same placement share a file, and so an index when timed).
time   pins the process to one CPU and faiss to one thread, and times every
       configuration in ROUNDS rounds. Each round visits every configuration
       once, in a new random order, and times WARMUP untimed searches and
       then every test query, one query per call, each separately (see
       ivf.query_times). A configuration's latency is the median over rounds
       of its mean time per query. Indexes stay built between visits while
       they fit in --cache-gb, otherwise they are rebuilt. Run it with its
       memory bound to the CPU's NUMA node (numactl --membind): with only a
       preference, indexes built when the node is short of free memory land
       on the other node and search up to 17% slower. A process on the
       timing CPU's SMT sibling slows the search, by about half for a busy
       numeric job, so --hold-sibling runs a program there meanwhile
       (scripts/spin.c, a PAUSE loop, about 6% slower than an idle sibling
       on yi), which makes the scheduler put other processes elsewhere.
       Each visit records the share of its time that other processes ran on
       the CPU and on the sibling; latency_quiet_ms is the median over the
       rounds in which both stayed below QUIET. Also records the faiss recall, the load on
       the machine during each round, and the environment. Writes
       results/<dataset>/retime.json and the time of every query in every
       round to retime.npz (retime_<target>.json and .npz for a target
       other than 0.9).
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import platform
import socket
import subprocess
import time

import faiss
import numpy as np

from qarep import data, ivf, placements as P, query_aware as qa
from scripts import collect, common

CAPS = [1, 1.5, 2, 2.5, 3]       # query-aware size caps
ROUNDS = 10
WARMUP = 50
QUIET = 0.05        # most busy time of other processes on the CPU and its sibling
WORK = "/mnt/data/ivf_proj/qa-replication-run/retime"


def suffix(target):
    """Names of the outputs for a recall target: retime.json for 0.9,
    retime_0.95.json for 0.95."""
    return "" if target == 0.9 else f"_{target:g}"


def configs(folder, target):
    """The configurations to time at recall target, each with the caps it
    serves and its first timing (None if it was never timed): each
    baseline's cheapest setting of at most max_size entries per vector and
    query-aware IVF's cheapest configuration under each cap in CAPS."""
    load = lambda name: json.load(open(os.path.join(folder, name)))
    base, qa_run = load("baselines.json"), load("query_aware.json")
    key = lambda b: " ".join(filter(None, [b["method"], collect.config(b), f"ell={b['ell']}"]))
    first = {}
    for b in ([b for c in base["curve"].values() for b in c.get(f"{target:g}", {}).values()]
              + [c[f"{target:g}"] for c in qa_run["curve"].values() if c.get(f"{target:g}")]
              + list(base["timed"].values()) + list(qa_run["summary"].values())):
        if b and "latency_ms" in b:
            first[key(b)] = b
    out = {}
    for method in base["timed"]:
        b = ivf.cheapest(base["runs"], method, target, base["max_size"])
        if b:
            out[key(b)] = dict(b, caps=[f"{base['max_size']:.2f}"])
    for cap in CAPS:
        b = ivf.cheapest(qa_run["runs"], "query-aware", target, cap)
        if b:
            out.setdefault(key(b), dict(b, caps=[]))["caps"].append(f"{cap:.2f}")
    for k, b in out.items():
        b["first"] = first.get(k)
    return out


def baseline(method, params, base, centroids, cand):
    if method in ("ivf", "top-r"):
        return P.top_r(cand, params.get("r", 1))
    if method == "soar":
        return P.soar(base, centroids, cand.ids[:, 0], [params["lam"]])[0]
    if method in ("closure", "spann"):
        return P.spann(cand, centroids, params["eps"], rng=method == "spann")
    if method == "rairs":
        return P.rairs(cand, strict=params["strict"])
    raise ValueError(method)


def place(args, log):
    ds, t, centroids, learn, learn_gt, _ = common.setup(args.dataset, "base", log)
    n = len(ds.base)
    todo = configs(os.path.join(args.out, ds.name), args.target)
    work = os.path.join(args.work, ds.name + suffix(args.target))
    os.makedirs(work, exist_ok=True)
    np.save(os.path.join(work, "centroids.npy"), centroids)

    placements = {}
    cand = P.candidates(ds.base, centroids)
    for key, b in todo.items():
        if b["method"] != "query-aware":
            placements[key] = baseline(b["method"], b["params"], ds.base, centroids, cand)
    del cand
    home = P.home(ds.base, centroids)
    for ell_train in sorted({b["params"]["ell_train"] for b in todo.values()
                             if b["method"] == "query-aware"}):
        mine = {k: b for k, b in todo.items()
                if b["method"] == "query-aware" and b["params"]["ell_train"] == ell_train}
        most = max(b["params"]["copies"] for b in mine.values())
        routes = ivf.route(learn, centroids, ds.metric, ell_train)
        points, lists, _, _ = qa.greedy(home, routes, learn_gt, t, max_copies=most)
        for key, b in mine.items():
            s = b["params"]["copies"]
            placements[key] = (np.concatenate([np.arange(n), points[:s]]),
                               np.concatenate([home, lists[:s]]))
        log(f"greedy ell_train={ell_train}: {most:,} copies")

    routes = ivf.route(ds.test, centroids, ds.metric, max(b["ell"] for b in todo.values()))
    manifest, files = [], {}
    for key, b in todo.items():
        points, lists = placements[key]
        got = ivf.evaluate(points, lists, n, t, routes, ds.gt, [b["ell"]])
        recall, entries = float(got["recall"][0]), float(got["entries"][0])
        same = abs(recall - b["recall"]) < 1e-9 and abs(entries - b["entries"]) < 1e-6 * entries
        log(f"{key}: recall {recall:.5f} (recorded {b['recall']:.5f}), candidates "
            f"{entries:,.1f} ({b['entries']:,.1f}){'' if same else '  MISMATCH'}")
        if not same:
            raise SystemExit(f"{key}: the rebuilt placement differs from the recorded one")
        points, lists = points.astype(np.int32), lists.astype(np.int32)
        digest = hashlib.sha256(points.tobytes() + lists.tobytes()).hexdigest()
        if digest not in files:
            files[digest] = f"placement{len(files)}.npz"
            np.savez(os.path.join(work, files[digest]), points=points, lists=lists)
        manifest.append(dict(key=key, file=files[digest], entries=len(points), method=b["method"],
                             params=b["params"], caps=b["caps"], size=b["size"], ell=b["ell"],
                             recall=b["recall"], candidates=b["entries"],
                             recorded=dict(latency_ms=b["first"] and b["first"]["latency_ms"],
                                           faiss_recall=b["first"] and b["first"]["faiss_recall"])))
    with open(os.path.join(work, "manifest.json"), "w") as f:
        json.dump(dict(dataset=ds.name, target=args.target, configs=manifest), f, indent=1)
    log(f"placed {len(manifest)} configurations in {work}")


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _busy(cpus):
    """Busy seconds of each CPU since boot, from /proc/stat."""
    out, tick = {}, os.sysconf("SC_CLK_TCK")
    for line in open("/proc/stat"):
        name, *v = line.split()
        if name[3:].isdigit() and int(name[3:]) in cpus:
            v = list(map(int, v))[:8]         # user nice system idle iowait irq softirq steal
            out[int(name[3:])] = (sum(v) - v[3] - v[4]) / tick
    return out


def _cpu_seconds(pid):
    """User and system CPU seconds of a process, from /proc."""
    v = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(v[11]) + int(v[12])) / os.sysconf("SC_CLK_TCK")


def environment(cpu):
    sys_cpu = f"/sys/devices/system/cpu/cpu{cpu}"
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    model = next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo")
                  if line.startswith("model name")), None)
    mem = {line.split(":")[0]: line.split()[1] for line in open("/proc/meminfo")}
    try:        # the memory policy (bind to the CPU's node, or the search reads remote memory)
        numa = subprocess.run(["numactl", "--show"], capture_output=True, text=True).stdout
        numa = {k.strip(): v.strip() for k, v in (line.split(":", 1) for line in numa.splitlines())
                if k.strip() in ("policy", "membind", "preferred node")}
    except OSError:
        numa = None
    return dict(host=socket.gethostname(), cpu_model=model, cpus=os.cpu_count(), cpu=cpu,
                cpu_siblings=_read(f"{sys_cpu}/topology/thread_siblings_list"),
                numa_node=next((int(e[4:]) for e in os.listdir(sys_cpu)
                                if e.startswith("node") and e[4:].isdigit()), None),
                memory_policy=numa, governor=_read(f"{sys_cpu}/cpufreq/scaling_governor"),
                mem_total_gb=int(mem["MemTotal"]) / 2 ** 20,
                mem_available_gb=int(mem["MemAvailable"]) / 2 ** 20,
                kernel=platform.release(), python=platform.python_version(),
                numpy=np.__version__, faiss=faiss.__version__,
                git_commit=git("rev-parse", "HEAD"),
                git_dirty=bool(git("status", "--porcelain", "--", "qarep", "scripts")),
                code_sha256={f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
                             for f in sorted(glob.glob("qarep/*.py") + glob.glob("scripts/*.py"))})


def time_configs(args, log):
    os.sched_setaffinity(0, {args.cpu})
    faiss.omp_set_num_threads(1)
    work = os.path.join(args.work, args.dataset + suffix(args.target))
    todo = json.load(open(os.path.join(work, "manifest.json")))["configs"]
    ds = data.load(args.dataset)
    (n, d), t = ds.base.shape, ivf.n_lists(len(ds.base))
    centroids = np.load(os.path.join(work, "centroids.npy"))
    siblings = {args.cpu} | {int(c) for c in (_read(
        f"/sys/devices/system/cpu/cpu{args.cpu}/topology/thread_siblings_list") or "")
        .replace("-", ",").split(",") if c}
    env = dict(environment(args.cpu), started=datetime.datetime.now(
        datetime.timezone.utc).isoformat(timespec="seconds"))
    log(f"{ds.name}: {len(todo)} configurations on CPU {args.cpu}, {args.rounds} rounds")
    cache, builds = {}, {c["file"]: [] for c in todo}

    def index_of(c):
        """The configuration's faiss index, built unless still cached (by
        placement file, least recently used evicted first)."""
        f = c["file"]
        if f in cache:
            cache[f] = cache.pop(f)
            return cache[f][0]
        need = common.index_bytes(c["entries"], d, t)
        while cache and sum(b for _, b in cache.values()) + need > args.cache_gb * 2 ** 30:
            cache.pop(next(iter(cache)))
        s0 = time.perf_counter()
        z = np.load(os.path.join(work, f))
        cache[f] = ivf.faiss_index(ds.base, centroids, ds.metric, z["points"], z["lists"]), need
        builds[f].append(time.perf_counter() - s0)
        return cache[f][0]

    sib_cpu = min(siblings - {args.cpu}, default=None)
    holder = None
    if args.hold_sibling and sib_cpu is not None:
        holder = subprocess.Popen(["taskset", "-c", str(sib_cpu), args.hold_sibling])
        env["sibling_held"] = dict(cpu=sib_cpu, program=args.hold_sibling)
    held = lambda: _cpu_seconds(holder.pid) if holder else 0.0
    faiss_recall = {}
    rng = np.random.default_rng(args.seed)
    times = np.zeros((len(todo), args.rounds, len(ds.test)), np.float32)
    # per visit: the share of its wall time that other processes ran on the
    # CPU, and on its sibling (not counting the holder)
    other, sibling = np.zeros((2, len(todo), args.rounds))
    rounds = []
    try:
        for r in range(args.rounds):
            order = rng.permutation(len(todo))
            busy0, cpu0, wall0 = _busy(siblings), time.process_time(), time.perf_counter()
            load0 = os.getloadavg()
            for i in order:
                c, index = todo[i], index_of(todo[i])
                if c["key"] not in faiss_recall:      # checked on the first visit
                    faiss_recall[c["key"]] = float(
                        ivf.faiss_recall(index, ds.test, ds.gt, c["ell"]))
                b0, p0, h0, w0 = _busy(siblings), time.process_time(), held(), time.perf_counter()
                times[i, r] = ivf.query_times(index, ds.test, c["ell"], ds.gt.shape[1], args.warmup)
                b1, p1, h1 = _busy(siblings), time.process_time(), held()
                w = time.perf_counter() - w0
                other[i, r] = max(0.0, b1[args.cpu] - b0[args.cpu] - (p1 - p0)) / w
                if sib_cpu is not None:
                    sibling[i, r] = max(0.0, b1[sib_cpu] - b0[sib_cpu] - (h1 - h0)) / w
            busy1, wall = _busy(siblings), time.perf_counter() - wall0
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
        quiet = (other[i] < QUIET) & (sibling[i] < QUIET)
        out.append(dict({k: c[k] for k in ("key", "method", "params", "caps", "size", "ell",
                                           "recall", "candidates", "recorded")},
                        faiss_recall=faiss_recall[c["key"]],
                        latency_ms=float(np.median(means)), round_means_ms=means.tolist(),
                        quiet_rounds=int(quiet.sum()),
                        latency_quiet_ms=float(np.median(means[quiet])) if quiet.any() else None,
                        cpu_other_share=other[i].tolist(), sibling_other_share=sibling[i].tolist(),
                        query_ms=dict(zip(("p10", "p50", "p90", "p99"),
                                          np.percentile(q, [10, 50, 90, 99]).tolist())),
                        placement=c["file"], build_seconds=builds[c["file"]]))
        fmt = lambda v, digits: "-" if v is None else f"{v:.{digits}f}"
        log(f"{c['key']}: {out[-1]['latency_ms']:.3f} ms (rounds {means.min():.3f}-"
            f"{means.max():.3f}; recorded {fmt(c['recorded']['latency_ms'], 3)}), faiss recall "
            f"{faiss_recall[c['key']]:.4f} (recorded {fmt(c['recorded']['faiss_recall'], 4)})")
    env["finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    folder, name = os.path.join(args.out, ds.name), "retime" + suffix(args.target)
    with open(os.path.join(folder, name + ".json"), "w") as f:
        json.dump(dict(dataset=ds.name, n=n, d=d, t=t, metric=ds.metric, n_test=len(ds.test),
                       k=ds.gt.shape[1], target=args.target, protocol=dict(
                           rounds=args.rounds, warmup=args.warmup, queries=len(ds.test),
                           threads=1, one_query_per_call=True, cache_gb=args.cache_gb,
                           seed=args.seed, quiet=QUIET, statistic="median over rounds of "
                           "the mean time per query"),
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
    ap.add_argument("--work", default=WORK, help="where placements are kept")
    ap.add_argument("--cpu", type=int, help="the CPU to time on (time)")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--cache-gb", type=float, default=128)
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
