"""Plot compatible historical and new CSVs; always choose a fresh output directory."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark_data import EXPERIMENTS, curves_for, load, source_info


LABELS = {"serial": "Serial", "base": "xPU MPI (slabs)", "v1": "xPU MPI v1 (2D)", "v2": "xPU MPI v2 (fused/SIMD)"}
COLORS = {"serial": "#555555", "base": "#0072B2", "v1": "#D55E00", "v2": "#009E73"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, help="New directory; required with multiple CSVs")
    args = parser.parse_args()
    rows = load(args.csv)
    # Validate the complete suite before writing any output.
    experiments = {exp: curves_for(rows, exp) for exp in EXPERIMENTS}
    if len(args.csv) > 1 and args.out is None:
        parser.error("Multiple inputs require --out pointing to a new directory")
    output = args.out or args.csv[0].parent / "plots"
    output.mkdir(parents=True, exist_ok=False)
    with (output / "sources.json").open("x") as handle:
        json.dump([source_info(path) for path in args.csv], handle, indent=2)
        handle.write("\n")
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})
    for exp, (axis, curves) in experiments.items():
        fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
        for solver, points in curves.items():
            x = [p[axis] for p in points]
            if exp == "size":
                y = [p["median_s"] for p in points]
                low = [p["q25_s"] for p in points]
                high = [p["q75_s"] for p in points]
            else:
                baseline = points[0]["median_s"]
                scale = 100 if exp.startswith("weak") else 1
                y = [scale * baseline / p["median_s"] for p in points]
                low = [scale * baseline / p["q75_s"] for p in points]
                high = [scale * baseline / p["q25_s"] for p in points]
            ax.plot(x, y, "o-", color=COLORS[solver], label=LABELS[solver])
            ax.fill_between(x, low, high, color=COLORS[solver], alpha=0.20, linewidth=0)
        first = next(iter(curves.values()))
        steps = first[0]["steps"]
        if exp == "size":
            ax.set(xlabel="Square grid side N (N × N cells)", ylabel=f"Runtime of {steps} steps [s]",
                   title="CPU runtime · 1 MPI rank, 1 Julia thread")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
        else:
            thread_axis = axis == "threads"
            fixed = "1 MPI rank" if thread_axis else f"{first[0]['threads']} Julia threads/rank"
            if exp.startswith("strong"):
                ideal = [p[axis] for p in first]
                ax.plot(ideal, ideal, "--", color="0.6", label="Ideal")
                title = f"Strong scaling · {first[0]['nx']} × {first[0]['ny']} cells"
                ylabel = "Speedup relative to own baseline"
            else:
                ax.axhline(100, ls="--", color="0.6", label="Ideal")
                title = f"Weak scaling · {first[0]['nx'] * first[0]['ny']:,} cells per {'thread' if thread_axis else 'rank'}"
                ylabel = "Weak scaling efficiency [%]"
            ax.set(xlabel="Julia threads (1 rank)" if thread_axis else "MPI ranks",
                   ylabel=ylabel, title=f"{title}\n{fixed}; {steps} steps")
            ax.set_ylim(bottom=0)
        ticks = [p[axis] for p in first]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(x) for x in ticks])
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.text(0.99, 0.005, "Median; shading: 25th–75th percentiles", ha="right", fontsize=8)
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{exp}.{extension}", bbox_inches="tight")
        plt.close(fig)
    print(f"Saved five plots (PNG + PDF) and summary.csv in {output}")


if __name__ == "__main__":
    main()
