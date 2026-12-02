"""Rebuild the figures for the retained final campaign from its original samples."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from benchmark_data import load
from plot import COLORS, LABELS, save_figure, scaling_figure, serial_speedup_figure

ROOT = Path(__file__).resolve().parent / "results"


def read_dataset(name, include_experimental):
    rows = load(ROOT / name / "samples.csv")
    return rows if include_experimental else [r for r in rows if r["solver"] != "gpu_v2"]


def resource_figure(points, xlabel, title):
    """Compare resource layouts at fixed grids without normalizing their times."""
    grids = sorted({(r["nx"], r["ny"]) for _, r in points})
    fig, axes = plt.subplots(len(grids), 1, figsize=(12, 4.5 * len(grids)), squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.73, hspace=0.45, bottom=0.08, top=0.94)
    for grid, ax in zip(grids, axes[:, 0]):
        for solver in ("base", "v1", "cpu_v2", "gpu_v2"):
            for hidden in (False, True):
                rows = sorted((x, r) for x, r in points
                              if (r["nx"], r["ny"]) == grid
                              and r["solver"] == solver and r["hide_communication"] == hidden)
                if not rows:
                    continue
                x = [x for x, _ in rows]
                ax.plot(x, [r["median_s"] for _, r in rows], marker="o",
                        linestyle="--" if hidden else "-", color=COLORS[solver],
                        label=LABELS[solver] + (" / hiding ON" if hidden else " / hiding OFF"))
                ax.fill_between(x, [r["q25_s"] for _, r in rows],
                                [r["q75_s"] for _, r in rows], color=COLORS[solver], alpha=0.15)
        ticks = sorted({x for x, _ in points})
        ax.set_xticks(ticks)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Runtime of 200 steps [s]")
        ax.set_title("{} / {} x {} cells".format(title, *grid))
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.text(0.09, 0.01, "Median; shading: 25th-75th percentiles. Lines are visual guides.", fontsize=8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png", "pdf"])
    parser.add_argument("--include-experimental", action="store_true")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})
    read = lambda name: read_dataset(name, args.include_experimental)
    cpu = read("cpu/scaling")
    local = [r for r in cpu if r["experiment"] in ("size", "strong_threads", "weak_threads")]
    serial = [r for r in local if r["solver"] == "serial"]
    tasks = [
        ("cpu_local", local, ("size", "strong_threads", "weak_threads", "strong_threads_runtime",
                              "weak_threads_runtime", "serial_speedup_threads")),
        ("cpu_mpi", [r for r in cpu if r["experiment"] == "strong_mpi"] + serial,
         ("strong_mpi", "strong_mpi_runtime", "serial_speedup_mpi")),
        ("cpu_weak", [r for r in cpu if r["experiment"] == "weak_mpi"], ("weak_mpi", "weak_mpi_runtime")),
        ("gpu", read("gpu/scaling") + serial,
         ("size", "strong_mpi", "weak_mpi", "strong_mpi_runtime", "weak_mpi_runtime", "serial_speedup_mpi")),
    ]
    outputs = [(group, name) for group, _, names in tasks for name in names]
    outputs += [("cpu_hybrid", "runtime"), ("cpu_placement", "runtime"), ("gpu_placement", "runtime")]
    for group, name in outputs:
        for extension in args.formats:
            target = args.out / group / (name + "." + extension)
            if target.exists() and not args.replace:
                parser.error("Output exists; use --replace: {}".format(target))
    for group, rows, names in tasks:
        dest = args.out / group
        dest.mkdir(parents=True, exist_ok=True)
        for name in names:
            if name.startswith("serial_speedup"):
                fig = serial_speedup_figure(rows, name.rsplit("_", 1)[1])
            else:
                runtime = name.endswith("_runtime")
                fig = scaling_figure(rows, name[:-8] if runtime else name, runtime)
            save_figure(fig, dest, name, args.formats)
    hybrid = [(r["threads"], r) for r in read("cpu/hybrid")]
    fig = resource_figure(hybrid, "Threads per MPI rank (288 total CPU cores)", "CPU hybrid layouts")
    dest = args.out / "cpu_hybrid"
    dest.mkdir(parents=True, exist_ok=True)
    save_figure(fig, dest, "runtime", args.formats)
    for backend in ("cpu", "gpu"):
        points = []
        for nodes, name in ((1, "one_node"), (2, "two_nodes"), (4, "four_nodes")):
            points.extend((nodes, r) for r in read(backend + "/placement/" + name))
        title = backend.upper() + " node placement / 4 total ranks"
        fig = resource_figure(points, "Compute nodes", title)
        dest = args.out / (backend + "_placement")
        dest.mkdir(parents=True, exist_ok=True)
        save_figure(fig, dest, "runtime", args.formats)
    print("Saved {} figures in {}".format(len(outputs), args.out))


if __name__ == "__main__":
    main()
