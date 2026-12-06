"""Exact TVD against the number of qubits for the single circuit and the boosted ensembles (results/scaling).

Mean and standard deviation over the seeds present for each size; sizes with fewer than five seeds are listed on stdout.

    uv run python scripts/plot_scaling.py --output out/paper/scaling.pdf
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plot_style import set_size

TOPOLOGIES = {"heavy_hex": ("Heavy-hex", "tab:blue"), "grid_2d": ("2D grid", "tab:orange"), "local": ("Fully connected", "tab:green")}
MODELS = {  # final_stats.json key: label, line style, marker face
    "baseline_stats": ("Baseline", "--", "white"),
    "final_stats": ("Ensemble", "-", None),
    "ensemble_fcfw_stats": ("FCFW", ":", None),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "scaling")
    parser.add_argument("--sizes", type=int, nargs="+", default=[12, 16, 20, 24, 28], help="sizes in the paper figure")
    parser.add_argument("--output", type=Path, default=ROOT / "out" / "paper" / "scaling.pdf")
    args = parser.parse_args()

    tvd = defaultdict(lambda: defaultdict(list))  # (topology, model) -> n -> [tvd per seed]
    for path in args.runs.glob("*/n*/seed_*/final_stats.json"):
        stats = json.loads(path.read_text())
        topology, n = path.parts[-4], int(path.parts[-3][1:])
        if n not in args.sizes:
            continue
        for model in MODELS:
            tvd[topology, model][n].append(stats[model]["tvd_exact"])

    fig, ax = plt.subplots(figsize=set_size(width=246), layout="constrained")
    for topology, (_, color) in TOPOLOGIES.items():
        for model, (_, style, face) in MODELS.items():
            by_n = tvd[topology, model]
            ns = sorted(by_n)
            if not ns:
                continue
            mean = np.array([np.mean(by_n[n]) for n in ns])
            sd = np.array([np.std(by_n[n], ddof=1) if len(by_n[n]) > 1 else 0.0 for n in ns])
            ax.errorbar(ns, mean, yerr=sd, color=color, linestyle=style, marker="o", markersize=3.5,
                        markerfacecolor=face or color, linewidth=1.2, capsize=2)
        incomplete = {n: len(v) for n, v in tvd[topology, "final_stats"].items() if len(v) < 5}
        if incomplete:
            print(f"{topology}: seeds per size below 5: {incomplete}")

    ax.set_xlabel("Number of qubits $n$")
    ax.set_ylabel(r"TVD$_{\mathrm{exact}}$")
    ax.set_ylim(0, 1)
    ax.set_xticks(sorted({n for d in tvd.values() for n in d}))
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=c, linewidth=1.2, label=l) for l, c in TOPOLOGIES.values()]
    handles += [Line2D([], [], color="black", linestyle=s, marker="o", markersize=3.5, markerfacecolor=f or "black",
                       linewidth=1.2, label=l) for l, s, f in MODELS.values()]
    fig.legend(handles=handles, loc="outside right center", frameon=False, fontsize=7)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
