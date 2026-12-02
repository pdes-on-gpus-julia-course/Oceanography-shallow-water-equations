"""Plot any campaign CSV separately from the benchmark. Python 3.6+, Matplotlib 3.3+."""
import argparse
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark_data import EXPERIMENTS, SOLVERS, solver_name, load, serial_comparisons, series_key, physics_key

LABELS = {"serial": "Serial", "base": "xPU MPI (slabs)", "v1": "xPU MPI v1 (2D)",
          "cpu_v2": "CPU v2", "gpu_v2": "GPU v2", "v2": "xPU MPI v2 (optional)"}
COLORS = {"serial": "#555555", "base": "#0072B2", "v1": "#D55E00",
          "cpu_v2": "#009E73", "gpu_v2": "#CC79A7", "v2": "#8C6D31"}
RUNTIME_PLOTS = tuple(e + "_runtime" for e in EXPERIMENTS if e != "size")
SERIAL_PLOTS = ("serial_speedup_threads", "serial_speedup_mpi")
PLOT_NAMES = EXPERIMENTS + RUNTIME_PLOTS + SERIAL_PLOTS
ALIASES = {
    "all": PLOT_NAMES,
    "runtime": ("size",) + RUNTIME_PLOTS,
    "strong": ("strong_threads", "strong_mpi", "strong_threads_runtime", "strong_mpi_runtime"),
    "weak": ("weak_threads", "weak_mpi", "weak_threads_runtime", "weak_mpi_runtime"),
    "speedup": ("strong_threads", "strong_mpi") + SERIAL_PLOTS,
    "efficiency": ("weak_threads", "weak_mpi"),
    "serial": SERIAL_PLOTS,
}


def label(row, mpi_threads=False):
    text = LABELS[row["solver"]]
    text += " [CUDA, 1 GPU/rank]" if row["backend"] == "gpu" else " [CPU]"
    if row["solver"] != "serial" and not row["use_mpi"]:
        text += " (no MPI)"
    if row["solver"] != "serial":
        text += " · hiding ON" if row["hide_communication"] else " · hiding OFF"
        if row["hide_communication"]:
            text += " (BW={},{})".format(row["bw_x"], row["bw_y"])
    if mpi_threads:
        text += " · {} threads/rank".format(row["threads"])
    return text


def physics_title(row):
    text = "{}; {} steps".format(row["case"], row["steps"])
    if row["cfl"] != 0.5 or row["lx"] != 20 or row["ly"] != 20:
        text += "; CFL={}, domain={}×{}".format(row["cfl"], row["lx"], row["ly"])
    return text


def ordered_series(groups):
    return sorted(groups.values(), key=lambda points: (
        SOLVERS.index(points[0]["solver"]), points[0]["backend"], points[0]["hide_communication"],
        points[0]["use_mpi"], points[0]["bw_x"], points[0]["bw_y"]))


def scaling_figure(rows, experiment, runtime=False):
    relevant = [r for r in rows if r["experiment"] == experiment]
    if not relevant:
        raise ValueError("No {} measurements".format(experiment))
    axis = "threads" if experiment.endswith("threads") else "ranks"
    size = experiment == "size"
    weak = experiment.startswith("weak")
    panels = defaultdict(lambda: defaultdict(list))
    for row in relevant:
        if size and (row["ranks"] != 1 or row["threads"] != 1):
            raise ValueError("Size measurements require one rank and one thread")
        if not size and axis == "threads" and row["ranks"] != 1:
            raise ValueError("Thread scaling requires one rank")
        grid = (row["base_nx"], row["base_ny"]) if weak else (row["nx"], row["ny"])
        panel = (0, 0, physics_key(row)) if size else grid + (physics_key(row),)
        series = series_key(row) + (() if axis == "threads" or size else (row["threads"],))
        panels[panel][series].append(row)
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 4.5 * len(panels)),
                             constrained_layout=True, squeeze=False)
    try:
        for (panel, groups), ax in zip(sorted(panels.items()), axes[:, 0]):
            series = ordered_series(groups)
            all_grids = sorted({(p["nx"], p["ny"]) for points in series for p in points},
                               key=lambda grid: (grid[0] * grid[1], grid))
            square = all(nx == ny for nx, ny in all_grids)
            categorical = {grid: i for i, grid in enumerate(all_grids)}
            worker_ticks = set()
            for points in series:
                points.sort(key=lambda p: (p["nx"] * p["ny"], p["nx"], p["ny"]) if size else p[axis])
                if not size and len({p[axis] for p in points}) != len(points):
                    raise ValueError("Ambiguous workers in one scaling curve")
                if weak and any(p["nx"] * p["ny"] != p["base_nx"] * p["base_ny"] * p[axis] for p in points):
                    raise ValueError("Weak scaling does not keep cells per worker constant")
                x = ([p["nx"] if square else categorical[(p["nx"], p["ny"])] for p in points]
                     if size else [p[axis] for p in points])
                worker_ticks.update(x)
                if size or runtime:
                    y = [p["median_s"] for p in points]
                    low = [p["q25_s"] for p in points]
                    high = [p["q75_s"] for p in points]
                else:
                    baseline = next((p["median_s"] for p in points if p[axis] == 1), None)
                    if baseline is None and points[0]["hide_communication"]:
                        # At one rank there is no neighbor. Use its measured OFF time.
                        key = series_key(dict(points[0], hide_communication=False))
                        baseline = next((p["median_s"] for group in series for p in group
                                         if p[axis] == 1 and series_key(p) == key
                                         and (axis != "ranks" or p["threads"] == points[0]["threads"])), None)
                    if baseline is None:
                        raise ValueError("{} requires a measured one-worker baseline; runtime plots remain available".format(experiment))
                    scale = 100 if weak else 1
                    y = [scale * baseline / p["median_s"] for p in points]
                    low = [scale * baseline / p["q75_s"] for p in points]
                    high = [scale * baseline / p["q25_s"] for p in points]
                row = points[0]
                style = "--" if row["hide_communication"] else "-"
                ax.plot(x, y, marker="s" if row["backend"] == "gpu" else "o", linestyle=style, linewidth=2,
                        color=COLORS[row["solver"]], label=label(row, axis == "ranks" and not size))
                ax.fill_between(x, low, high, color=COLORS[row["solver"]], alpha=0.15, linewidth=0)
            first = series[0][0]
            if size:
                if square:
                    ax.set_xscale("log", base=2)
                    ax.set_xticks([nx for nx, ny in all_grids])
                    ax.set_xticklabels([str(nx) for nx, ny in all_grids])
                    ax.set_xlabel("Square grid side N (N × N cells)")
                else:
                    ax.set_xticks(list(range(len(all_grids))))
                    ax.set_xticklabels(["{}×{}".format(*grid) for grid in all_grids], rotation=45)
                    ax.set_xlabel("Global grid (nx × ny)")
                ax.set_title("Runtime · 1 rank, 1 host thread; CUDA: 1 GPU\n" + physics_title(first))
            else:
                ticks = sorted(worker_ticks)
                ax.set_xscale("log", base=2)
                ax.set_xticks(ticks)
                ax.set_xticklabels([str(t) for t in ticks], rotation=45)
                gpu = any(p["backend"] == "gpu" for points in series for p in points)
                ax.set_xlabel("Julia threads (1 rank)" if axis == "threads" else
                              "MPI ranks (CUDA: one GPU per rank)" if gpu else "MPI ranks")
                grid_text = ("{}×{} base cells per worker".format(panel[0], panel[1]) if weak
                             else "{}×{} global cells".format(panel[0], panel[1]))
                ax.set_title("{} scaling · {}\n{}".format("Weak" if weak else "Strong", grid_text, physics_title(first)))
            if size or runtime:
                ax.set_yscale("log")
                ax.set_ylabel("Runtime of {} steps [s]".format(first["steps"]))
            else:
                if weak:
                    ax.axhline(100, color="0.6", ls=":", label="Ideal")
                    ax.set_ylabel("Weak scaling efficiency [%]")
                else:
                    ticks = sorted(worker_ticks)
                    ax.plot(ticks, ticks, color="0.6", ls=":", label="Ideal")
                    ax.set_ylabel("Speedup relative to own 1-worker baseline")
                ax.set_ylim(bottom=0)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8, handlelength=3, loc="upper left", bbox_to_anchor=(1.02, 1))
        fig.text(0.99, -0.025,
                 "Solver curves: solid = hiding OFF; dashed = hiding ON.\nMedian; shading: 25th–75th percentiles",
                 ha="right", va="top", fontsize=8)
        return fig
    except Exception:
        plt.close(fig)
        raise


def serial_speedup_figure(rows, mode, threads_per_rank=None):
    comparisons = serial_comparisons(rows, mode, threads_per_rank)
    if not comparisons:
        raise ValueError("No matching serial baselines and {} measurements; use --serial-baseline when planning".format(mode))
    worker_key = "threads" if mode == "threads" else "ranks"
    panels = defaultdict(list)
    for row in comparisons:
        key = series_key(row) + (() if mode == "threads" else (row["threads"],))
        panels[key].append(row)
    groups = sorted(panels.values(), key=lambda values: (SOLVERS.index(values[0]["solver"]),
                                                       values[0]["backend"], values[0]["hide_communication"],
                                                       values[0]["threads"] if mode == "mpi" else 0))
    workers = sorted({p[worker_key] for p in comparisons})
    grids = sorted({(p["nx"], p["ny"]) for p in comparisons}, key=lambda grid: (grid[0] * grid[1], grid))
    fig, axes = plt.subplots(len(groups), 1, figsize=(9, 3.8 * len(groups)), sharex=True, sharey=True,
                             constrained_layout=True, squeeze=False)
    palette, markers = plt.get_cmap("tab10"), ("o", "s", "^", "D", "v", "P", "X")
    for values, ax in zip(groups, axes[:, 0]):
        for index, grid in enumerate(grids):
            points = sorted((p for p in values if (p["nx"], p["ny"]) == grid), key=lambda p: p[worker_key])
            if not points:
                continue
            x, y = [p[worker_key] for p in points], [p["speedup"] for p in points]
            color = palette(index % 10)
            ax.plot(x, y, color=color, marker=markers[index % len(markers)], linewidth=2,
                    linestyle="--" if points[0]["hide_communication"] else "-",
                    markersize=6, label="{} × {}".format(*grid))
            ax.fill_between(x, [p["speedup_low"] for p in points], [p["speedup_high"] for p in points],
                            color=color, alpha=0.15, linewidth=0)
        ax.axhline(1, color="0.5", ls=":", label="Serial (=1×)")
        ax.set(title=label(values[0], mode == "mpi"), ylabel="Speedup over serial")
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, max(p["speedup_high"] for p in comparisons) * 1.15)
        ax.set_xticks(workers)
        ax.set_xticklabels([str(t) for t in workers], rotation=45)
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9, ncol=3, loc="upper left", handlelength=3)
    axes[-1, 0].set_xlabel("Julia threads (1 MPI rank)" if mode == "threads" else
                          "MPI ranks (CUDA: one GPU/rank; fixed host threads/rank in each panel)")
    fig.suptitle("Speedup over serial at the same grid · {} steps".format(comparisons[0]["steps"]), fontsize=14)
    fig.text(0.99, -0.025,
             "Solver curves: solid = hiding OFF; dashed = hiding ON.\n"
             "Markers: measured runs. Lines: visual guides. Shading: parallel IQR; serial median fixed.",
             ha="right", va="top", fontsize=8)
    return fig


def save_figure(fig, output, name, formats):
    for extension in formats:
        temporary = output / ".{}.tmp.{}".format(name, extension)
        fig.savefig(temporary, bbox_inches="tight")
        os.replace(str(temporary), str(output / "{}.{}".format(name, extension)))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV samples to plot; no archived dataset is selected automatically")
    parser.add_argument("--also", type=Path, nargs="+", default=[], help="Additional disjoint CSVs with the same protocol and placement policy")
    parser.add_argument("--plots", nargs="+", choices=PLOT_NAMES + tuple(ALIASES), default=["all"])
    parser.add_argument("--solvers", type=solver_name, nargs="+", choices=SOLVERS)
    parser.add_argument("--backend", choices=("cpu", "gpu", "both"), default="both")
    parser.add_argument("--hide-communication", choices=("off", "on", "both"), default="both")
    parser.add_argument("--threads-per-rank", type=int, help="MPI serial-relative comparison filter")
    parser.add_argument("--out", type=Path, help="Default: plots/ beside the input CSV")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png", "pdf"])
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    rows = load([args.csv] + args.also)
    if args.solvers:
        rows = [r for r in rows if r["solver"] in args.solvers or r["solver"] == "serial"]
    if args.backend != "both":
        rows = [r for r in rows if r["solver"] == "serial" or r["backend"] == args.backend]
    if args.hide_communication != "both":
        rows = [r for r in rows if r["solver"] == "serial" or r["hide_communication"] == (args.hide_communication == "on")]
    selected = list(dict.fromkeys(p for name in args.plots for p in ALIASES.get(name, (name,))))
    explicit = {p for p in args.plots if p in PLOT_NAMES}
    output = args.out or args.csv.parent / "plots"
    for name in selected:
        for extension in args.formats:
            if (output / "{}.{}".format(name, extension)).exists() and not args.replace:
                parser.error("Output exists; use --replace: {}".format(output / name))
    figures = []
    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})
    try:
        for name in selected:
            try:
                if name in SERIAL_PLOTS:
                    figure = serial_speedup_figure(rows, name.rsplit("_", 1)[1], args.threads_per_rank)
                else:
                    runtime = name.endswith("_runtime")
                    figure = scaling_figure(rows, name[:-8] if runtime else name, runtime)
                figures.append((name, figure))
            except ValueError as error:
                if name in explicit:
                    parser.error(str(error))
                print("Skipping {}: {}".format(name, error))
        if not figures:
            parser.error("No requested plots can be made with this CSV")
        output.mkdir(parents=True, exist_ok=True)
        for name, figure in figures:
            save_figure(figure, output, name, args.formats)
        print("Saved {} plots in {} ({})".format(len(figures), output, ", ".join(args.formats)))
    finally:
        plt.close("all")


if __name__ == "__main__":
    main()
