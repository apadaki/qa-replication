"""Index size against search cost at recall@100 >= 0.9, on one dataset.

    python -m scripts.plot_size llama-128-ip

Reads results/<dataset>/{baselines,query_aware,query_aware_cold}.json. Each
baseline is one dot: its cheapest configuration (fewest candidates) of at
most 3 entries per vector. Query-aware IVF is a line: its cheapest
configuration under each size cap, from vanilla IVF (solid) and, if run, from
an empty index (dashed), up to the size of its cheapest configuration with no
cap. The left panel shows candidates scanned, the right one the measured
single-thread latency of the same configurations. Writes
results/<dataset>/size_vs_cost.{png,pdf}.
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

QA_COLOR, BASE_COLOR = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BASELINES = {"ivf": ("vanilla IVF (r = 1)", "o"), "top-r": ("top-r, r = 2", "s"),
             "soar": ("SOAR", "D"), "closure": ("ε-closure", "^"),
             "spann": ("SPANN", "v"), "rairs": ("RAIRS", "P")}


def log_ticks(lo, hi):
    """1-2-5 ticks covering [lo, hi], or finer ones if that gives fewer than 3."""
    for mults in ((1, 2, 5), (1, 1.5, 2, 3, 5, 7)):
        ticks = [round(m * 10 ** e, 6)
                 for e in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
                 for m in mults if lo <= m * 10 ** e <= hi]
        if len(ticks) >= 3:
            return ticks
    return ticks


def label(v):
    if v >= 1000:
        return f"{v / 1000:g}k"
    return f"{v:g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    folder = os.path.join(args.out, args.dataset)
    base = json.load(open(os.path.join(folder, "baselines.json")))
    qa = json.load(open(os.path.join(folder, "query_aware.json")))
    target = qa["target"]
    lines = [("query-aware IVF", "-", qa)]
    cold = os.path.join(folder, "query_aware_cold.json")
    if os.path.exists(cold):
        lines.append(("query-aware IVF from an empty index", "--", json.load(open(cold))))
    # each line: the pick under every size cap, up to the uncapped pick's size
    lines = [(name, style, [(float(c), b) for c, b in run["summary"].items()
                            if b and c.lower() != "none" and "latency_ms" in b])
             for name, style, run in lines]
    dots = base["timed"]
    max_size = max([base["max_size"]] + [b["size"] for _, _, line in lines
                                          for _, b in line[-1:]])
    lines = [(name, style, [(c, b) for c, b in line if c <= max_size + 1e-9])
             for name, style, line in lines]

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, ylabel in zip(axes, ("entries", "latency_ms"),
                               ("candidates scanned per query", "latency per query (ms)")):
        for name, style, line in lines:
            ax.plot([c for c, _ in line], [b[key] for _, b in line], style,
                    color=QA_COLOR, lw=2, label=name, zorder=2)
        for method, (name, marker) in BASELINES.items():
            if method in dots:
                ax.plot(dots[method]["size"], dots[method][key], marker, ms=8,
                        color=BASE_COLOR, mec="white", mew=1.5, label=name, zorder=3)
        values = [b[key] for _, _, line in lines for _, b in line] + [
            b[key] for b in dots.values()]
        lo, hi = min(values) / 1.3, max(values) * 1.3
        ax.set_yscale("log")
        ticks = log_ticks(lo, hi)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels([label(v) for v in ticks])
        ax.set_ylim(lo, hi)
        ax.set_xlim(min([0.95] + [c - 0.05 for _, _, line in lines for c, _ in line[:1]]),
                    max_size + 0.05)
        ax.set_xlabel("index size (entries per vector, × vanilla IVF)")
        ax.set_ylabel(f"{ylabel}\nat recall@100 ≥ {target}")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(length=0)
    axes[0].set_title(f"{base['dataset']}: n = {base['n']:,}, t = {base['t']} lists",
                      loc="left", fontsize=10, color=TEXT_2)
    axes[1].set_title("one thread, one query per call", loc="left", fontsize=10,
                      color=TEXT_2)
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(folder, f"size_vs_cost.{ext}"), dpi=200)
    print(f"wrote {folder}/size_vs_cost.{{png,pdf}}")


if __name__ == "__main__":
    main()
