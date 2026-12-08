"""Plot a completed Stoker refinement run. Requires only Matplotlib (repo requirements.txt)."""
import argparse
import csv
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plot_style import configure_style, new_figure, save_figure

VALIDATION_FORMATS = ("pdf", "png")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def numbers(rows, key):
    return [float(row[key]) for row in rows]


def load_run(directory):
    if not directory.is_dir():
        raise ValueError(
            "Run directory not found: {}. Copy the complete data directory from ALPS "
            "or commit the selected data there and pull it here.".format(directory))
    if not (directory / "COMPLETE").is_file() or (directory / "RUNNING").exists():
        raise ValueError("Run is incomplete: {} (COMPLETE marker required)".format(directory))
    rows = read_csv(directory / "summary.csv")
    if not rows:
        raise ValueError("Empty summary")
    rows.sort(key=lambda row: int(row["nx"]))
    if len({int(row["nx"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate resolutions")
    fixed = ("solver", "backend", "ranks", "threads", "use_mpi", "hide_communication",
             "cfl", "final_time", "g", "lx", "ly", "h_left", "h_right")
    for row in rows:
        if any(row[key] != rows[0][key] for key in fixed):
            raise ValueError("A refinement study must keep solver, execution settings and physics fixed")
        positive = ("dx", "dy", "l1_h", "l1_u", "relative_l1_h", "relative_l1_u")
        if any(not math.isfinite(float(row[k])) or float(row[k]) <= 0 for k in positive):
            raise ValueError("Invalid spacing/error at nx={}".format(row["nx"]))
        if float(row["final_time"]) >= float(row["wall_arrival_time"]):
            raise ValueError("Reference is invalid after wall arrival")
    return rows


def title(row):
    layout = "MPI: {} ranks".format(row["ranks"]) if row["use_mpi"] == "true" else "no MPI"
    return "Stoker / {} / {} / {} / t={:g}, CFL={:g}".format(
        row["solver"], row["backend"].upper(), layout, float(row["final_time"]), float(row["cfl"]))


def save(fig, output, name, formats):
    save_figure(fig, output, name, formats)


def profile_figure(directory, rows, field):
    fig, ax = new_figure()
    dense = read_csv(directory / ("exact_{}.csv".format(field)))
    colors = plt.get_cmap("viridis")
    for index, row in enumerate(rows):
        path = directory / "{}_nx{}_ny{}.csv".format(field, row["nx"], row["ny"])
        profile = read_csv(path)
        expected = int(row["nx"]) + (field == "velocity")
        if len(profile) != expected:
            raise ValueError("Unexpected profile length: {}".format(path))
        ax.plot(numbers(profile, "x"), numbers(profile, "numerical"),
                color=colors(0.15 + 0.7 * index / max(1, len(rows) - 1)),
                linewidth=1.4, label="{} x {}".format(row["nx"], row["ny"]))
    ax.plot(numbers(dense, "x"), numbers(dense, "exact"), color="black",
            linewidth=1.5, linestyle="--", label="Analytical Stoker")
    ax.axvline(float(rows[0]["bore_exact_x"]), color="0.55", linestyle=":", label="Exact bore position")
    ax.set(xlabel="x", ylabel="Water depth h" if field == "depth" else "x-velocity u",
           title=title(rows[0]))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    return fig


def convergence_figure(rows):
    fig, ax = new_figure()
    for spine in ax.spines.values():
        spine.set_visible(True)
    dx = numbers(rows, "dx")
    for field, color, marker in (("h", "#0072B2", "o"), ("u", "#D55E00", "s")):
        error = numbers(rows, "l1_" + field)
        ax.loglog(dx, error, marker=marker, color=color, label=f"Measured L1 error in {field}")
        ax.loglog(dx, [error[-1] * x / dx[-1] for x in dx], "--", color=color,
                  alpha=0.75, zorder=1, label=rf"$O(\Delta x)$ guide for {field}")
    ax.set_xticks(dx, labels=[f"{x:.4g}" for x in dx])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set(xlabel=r"Grid spacing $\Delta x$", ylabel="Discrete L1 error",
           title=title(rows[0]) + "\nDiscrete L1 norms; reference sampled at centres/faces")
    ax.grid(which="both", alpha=0.25)
    ax.legend()
    return fig


def order_figure(rows):
    fig, ax = new_figure()
    for variable, label in (("h", "Depth h"), ("u", "Velocity u")):
        valid = [r for r in rows if math.isfinite(float(r["order_l1_" + variable]))]
        ax.plot([int(r["nx"]) for r in valid], numbers(valid, "order_l1_" + variable), "o-", label=label)
    ax.axhline(1, color="0.5", linestyle="--", label="p=1 guide")
    ax.set(xlabel="Finer nx in each consecutive grid pair", ylabel="Observed order p",
           title="Observed L1 convergence")
    ax.set_xscale("log", base=2)
    ax.set_xticks([int(r["nx"]) for r in rows])
    ax.set_xticklabels([r["nx"] for r in rows])
    ax.grid(alpha=0.25)
    ax.legend()
    return fig


def bore_figure(rows):
    fig, ax = new_figure()
    valid = [r for r in rows if math.isfinite(float(r["bore_abs_error"]))]
    if valid:
        # A linear error axis also displays an exactly zero position error.
        ax.plot(numbers(valid, "dx"), numbers(valid, "bore_abs_error"), "o-", label="Interpolated half-height crossing")
    else:
        ax.text(0.5, 0.5, "No unique downstream crossing detected", ha="center", transform=ax.transAxes)
    ax.set(xlabel="Grid spacing dx", ylabel="Absolute bore-position error", ylim=(0, None),
           title="Bore location diagnostic: h = (h_middle + h_right)/2")
    ax.grid(alpha=0.25)
    if valid:
        ax.legend(fontsize=9)
    return fig


def write_table(output, rows):
    # A short presentation-ready table, with the full raw diagnostics left in summary.csv.
    with (output / "convergence_table.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = ("nx", "ny", "dx", "final_time", "relative_l1_h", "relative_l1_u",
                   "order_l1_h", "order_l1_u", "bore_abs_error", "max_volume_relative_error", "max_abs_vy")
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: row[k] for k in columns} for row in rows)
    print(" nx    ny    L1rel h [%]  L1rel u [%]    p(h)    p(u)    bore |error|")
    for row in rows:
        print("{nx:>4}  {ny:>4}    {h:10.5f}   {u:10.5f}  {ph:6.3f}  {pu:6.3f}    {b:.5g}".format(
            nx=row["nx"], ny=row["ny"], h=100 * float(row["relative_l1_h"]),
            u=100 * float(row["relative_l1_u"]), ph=float(row["order_l1_h"]),
            pu=float(row["order_l1_u"]), b=float(row["bore_abs_error"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed run directory containing summary.csv")
    parser.add_argument("--out", type=Path, help="Figure directory (default: numerical_validation/figures/RUN_NAME)")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=list(VALIDATION_FORMATS))
    parser.add_argument("--replace", action="store_true", help="Replace selected figure files in an existing output directory")
    args = parser.parse_args()
    try:
        rows = load_run(args.run)
        output = args.out or Path(__file__).resolve().parent / "figures" / args.run.resolve().name
        output.mkdir(parents=True, exist_ok=args.replace)
        configure_style()
        for field in ("depth", "velocity"):
            save(profile_figure(args.run, rows, field), output, "profiles_" + field, args.formats)
        save(convergence_figure(rows), output, "l1_convergence", args.formats)
        save(order_figure(rows), output, "observed_order", args.formats)
        save(bore_figure(rows), output, "bore_position_error", args.formats)
        write_table(args.run, rows)
        print("Figures: {}".format(output))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, "Error: {}\n".format(error))


if __name__ == "__main__":
    main()
