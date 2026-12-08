"""What the re-timing protocol itself changes in the measured latency.

    numactl --membind=1 python -m scripts.retime_overhead --cpu 101 \
        --hold-sibling spin glove-200-cosine:"ivf ell=282" ...

For each DATASET:KEY (a configuration placed by scripts/retime.py), on one
CPU and one faiss thread: passes alternating with the PAUSE program on the
CPU's SMT sibling off and on (off, on, on, off, ...), each 50 warm-up
searches and then every test query timed one per call; the mean over all
test queries and over the first 200, with the holder off and on (median
over passes); and the first timing's protocol (ivf.latency, holder off).
Writes results/retime_overhead.json.
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np

from qarep import data, ivf
from scripts.retime import WORK, environment


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("configs", nargs="+", metavar="DATASET:KEY")
    ap.add_argument("--cpu", type=int, required=True)
    ap.add_argument("--hold-sibling", required=True, metavar="PROGRAM")
    ap.add_argument("--pairs", type=int, default=3, help="passes with the holder off (and on)")
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--out", default="results/retime_overhead.json")
    args = ap.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    sibs = open(f"/sys/devices/system/cpu/cpu{args.cpu}/topology/thread_siblings_list").read()
    sib = min({int(c) for c in sibs.strip().replace("-", ",").split(",")} - {args.cpu})
    order = ([False, True, True, False] * args.pairs)[:2 * args.pairs]
    rows = []
    for arg in args.configs:
        name, key = arg.split(":", 1)
        work = os.path.join(args.work, name)
        c = next(c for c in json.load(open(os.path.join(work, "manifest.json")))["configs"]
                 if c["key"] == key)
        ds = data.load(name)
        z = np.load(os.path.join(work, c["file"]))
        index = ivf.faiss_index(ds.base, np.load(os.path.join(work, "centroids.npy")),
                                ds.metric, z["points"], z["lists"])
        passes = {False: [], True: []}
        for held in order:
            holder = subprocess.Popen(["taskset", "-c", str(sib), args.hold_sibling]) if held else None
            try:
                time.sleep(0.2 if held else 0)
                passes[held].append(1e3 * ivf.query_times(index, ds.test, c["ell"]))
            finally:
                if holder:
                    holder.kill()
                    holder.wait()
        row = dict(dataset=name, key=key, ell=c["ell"], first_timing_ms=c["recorded"]["latency_ms"],
                   paper_protocol_ms=1e3 * ivf.latency(index, ds.test, c["ell"]))
        for held, ts in passes.items():
            s = "on" if held else "off"
            row[f"all_{s}_ms"] = float(np.median([t.mean() for t in ts]))
            row[f"first200_{s}_ms"] = float(np.median([t[:200].mean() for t in ts]))
        print(json.dumps(row), flush=True)
        rows.append(row)
        del index
    with open(args.out, "w") as f:
        json.dump(dict(environment=environment(args.cpu), sibling=sib, pairs=args.pairs,
                       rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
