"""Shared vector-first style and checked export for scientific figures."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text

DEFAULT_FORMATS = ("pdf",)
FIGURE_SIZE = (7.2, 4.5)
COLORS = {"serial": "#666666", "base": "#0072B2", "v1": "#D55E00",
          "cpu_v2": "#009E73", "gpu_v2": "#CC79A7", "v2": "#8C6D31"}


def configure_style():
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.titlesize": 11, "axes.titleweight": "normal", "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "lines.linewidth": 1.5, "lines.markersize": 4.5,
        "grid.linewidth": 0.5, "grid.alpha": 0.25, "legend.frameon": False,
        "figure.figsize": FIGURE_SIZE, "figure.dpi": 120, "savefig.dpi": 200,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.08, "figure.constrained_layout.h_pad": 0.08,
        "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
        "svg.fonttype": "none", "text.usetex": False,
    })


def new_figure(**kwargs):
    return plt.subplots(figsize=FIGURE_SIZE, constrained_layout=True, **kwargs)


def check_text_bounds(fig):
    """Catch clipped visible labels before writing a fixed-size PDF page."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    page = fig.bbox
    # Matplotlib keeps labels for locator ticks outside the current view, but
    # never paints them. Do not mistake those dormant labels for clipping.
    outside = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if tick.get_loc() < lo or tick.get_loc() > hi:
                    outside.update((id(tick.label1), id(tick.label2)))
    for text in fig.findobj(Text):
        if id(text) in outside or not text.get_visible() or not text.get_text().strip():
            continue
        bounds = text.get_window_extent(renderer)
        if bounds.width == 0 or bounds.height == 0:
            continue
        if (bounds.x0 < page.x0-2 or bounds.y0 < page.y0-2 or
                bounds.x1 > page.x1+2 or bounds.y1 > page.y1+2):
            raise ValueError("Text outside figure margins: {!r}".format(text.get_text()))


def save_figure(fig, output, name, formats=DEFAULT_FORMATS):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    check_text_bounds(fig)
    try:
        for extension in formats:
            target = output / (name + "." + extension)
            temporary = output / ("." + name + ".tmp." + extension)
            options = {"facecolor": "white"}
            if extension == "pdf":
                options["metadata"] = {"Title": name.replace("_", " "),
                    "Creator": "Shallow-water scientific plotting", "CreationDate": None, "ModDate": None}
            fig.savefig(temporary, format=extension, **options)
            os.replace(str(temporary), str(target))
    finally:
        plt.close(fig)
