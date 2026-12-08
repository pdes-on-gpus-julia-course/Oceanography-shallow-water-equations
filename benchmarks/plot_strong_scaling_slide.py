"""Extend the slide's pass-1 strong-scaling curves with the 8/16-GPU run.

Run from the repository root with Python and Matplotlib installed.
The original 1/2/4-GPU points and one-GPU references come from pass 1.
The 8/16-GPU points were measured in a separate allocation, job 5560938.
v1 uses boundary widths (2,2) in pass 1 and (8,2) in the extension.
"""
from pathlib import Path

from benchmark_data import load, physics_key, series_key
from plot import COLORS, configure_style, new_figure, save_figure


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "data/gpu_pass_01.csv"
EXTENSION = ROOT / "runs/swe_strong_gpu_extension-5560938/samples.csv"
OUTPUT = ROOT / "figures"


def main():
    original = [row for row in load(BASELINE)
                if row["experiment"] == "strong_mpi"
                and row["backend"] == "gpu"
                and (row["nx"], row["ny"]) == (8192, 8192)
                and row["solver"] in ("base", "v1")
                and row["ranks"] in (1, 2, 4)]
    extension = load(EXTENSION)
    if len(extension) != 8 or any(
        row["experiment"] != "strong_mpi" or row["backend"] != "gpu"
        or (row["nx"], row["ny"]) != (8192, 8192)
        or row["solver"] not in ("base", "v1") or row["ranks"] not in (8, 16)
        for row in extension
    ):
        raise ValueError("Expected eight GPU strong-scaling configurations at 8/16 ranks")
    rows = original + extension
    if len({physics_key(row) for row in rows}) != 1:
        raise ValueError("Original and extension physics/protocol differ")
    configure_style()
    variants = [
        ("gpu_strong_speedup_slide", ("base",), False),
        ("gpu_strong_speedup_v1_slide", ("v1",), False),
        ("gpu_strong_speedup_base_v1_slide", ("base", "v1"), False),
        ("gpu_strong_speedup_iqr", ("base", "v1"), True),
    ]
    for name, solvers, show_iqr in variants:
        fig, ax = new_figure()
        ax.plot([1, 16], [1, 16], ":", color="0.5", linewidth=1)
        for solver in solvers:
            reference, = [row for row in original if row["solver"] == solver
                          and row["ranks"] == 1 and not row["hide_communication"]]
            for hidden in (False, True):
                points = [reference] + sorted(
                    [row for row in rows if row["solver"] == solver
                     and row["ranks"] > 1 and row["hide_communication"] == hidden],
                    key=lambda row: row["ranks"],
                )
                if [row["ranks"] for row in points] != [1, 2, 4, 8, 16]:
                    raise ValueError("Missing or duplicate coordinates")
                reference_key = series_key(reference)
                for point in points:
                    # The extension launcher explicitly selected (8,2) for both solvers.
                    # Preserve this provenance in the figure rather than treating v1
                    # as having identical hiding parameters across allocations.
                    expected_width = 8 if point["ranks"] >= 8 else reference["bw_x"]
                    if (point["bw_x"] != expected_width
                            or series_key(dict(point, hide_communication=False,
                                               bw_x=reference["bw_x"])) != reference_key
                            or point["threads"] != reference["threads"]):
                        raise ValueError("Reference and measured configuration differ")
                x = [row["ranks"] for row in points]
                speedup = [reference["median_s"] / row["median_s"] for row in points]
                label = ("Base" if solver == "base" else "v1") + (", ON" if hidden else ", OFF")
                ax.plot(x, speedup, "o--" if hidden else "o-",
                        color=COLORS[solver], label=label)
                if show_iqr:
                    lower = [reference["median_s"] / row["q75_s"] for row in points]
                    upper = [reference["median_s"] / row["q25_s"] for row in points]
                    # The normalized one-GPU reference is exactly one.
                    lower[0] = upper[0] = 1.0
                    ax.fill_between(x, lower, upper, color=COLORS[solver], alpha=0.12)
                # Close endpoint pairs need separated labels and leader lines.
                offset = (10 if hidden else -10) if solver == "base" else (-10 if hidden else 10)
                ax.annotate("{:.2f}×".format(speedup[-1]), (16, speedup[-1]),
                            xytext=(13, offset), textcoords="offset points",
                            color=COLORS[solver], va="center",
                            arrowprops=dict(arrowstyle="-", color=COLORS[solver], lw=0.7))
                print("{}: {} GPUs, {:.4f} ms/step, {:.4f}x speedup".format(
                    label, x[-1], points[-1]["median_s"] * 1000 / points[-1]["steps"], speedup[-1]))
        ax.set_xticks([1, 2, 4, 8, 16], labels=["1", "2", "4", "8", "16"])
        ax.set_xlim(0, 19)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("GPUs")
        ax.set_ylabel("Speedup")
        ax.set_title("GPU | 8192 × 8192")
        ax.grid(True)
        ax.legend(loc="upper left")
        note = "8–16 GPUs measured in a separate allocation"
        if "v1" in solvers:
            note += "\nv1 hiding width changes from (2,2) to (8,2)"
        fig.supxlabel(note, fontsize=8)
        save_figure(fig, OUTPUT, name, ("pdf", "png"))


if __name__ == "__main__":
    main()
