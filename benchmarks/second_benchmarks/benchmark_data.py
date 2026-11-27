"""Shared CSV validation and provenance; requires only Python's standard library."""
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

EXPERIMENTS = ("size", "strong_threads", "strong_mpi", "weak_threads", "weak_mpi")
SOLVERS = ("serial", "base", "v1", "v2")
CONFIG = ("experiment", "solver", "ranks", "threads", "nx", "ny")
PROTOCOL = ("steps", "warmup_steps", "warmup_runs", "repeats")
INTEGERS = ("ranks", "threads", "nx", "ny", *PROTOCOL, "sample")
FIELDS = ("experiment", "solver", "ranks", "threads", "nx", "ny", *PROTOCOL,
          "sample", "runtime_s", "physical_time", "hmin", "volume_error")
HARDWARE_KEYS = ("Architecture", "CPU(s)", "Model name", "Thread(s) per core",
                 "Core(s) per socket", "Socket(s)")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_info(path):
    path = Path(path).resolve()
    hardware = path.parent / "hardware.txt"
    signature = {}
    environment, nodes = None, None
    if hardware.is_file():
        for line in hardware.read_text().splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip() in HARDWARE_KEYS:
                signature[key.strip()] = value.strip()
    else:
        sidecar = Path(str(path) + ".provenance.json")
        if sidecar.is_file():
            provenance = json.loads(sidecar.read_text())
            signature = provenance["hardware"]
            environment = provenance.get("environment")
            nodes = provenance.get("nodes")
    metadata = path.parent / "metadata.txt"
    if metadata.is_file():
        contents = metadata.read_text()
        environment = next((line for line in contents.splitlines()
                            if line.startswith("uenv=")), None)
        match = re.search(r"\bNumNodes=(\d+)", contents)
        nodes = int(match[1]) if match else None
    return {"path": str(path), "sha256": digest(path), "hardware": signature,
            "environment": environment, "nodes": nodes}


def read_samples(paths):
    """Keep original CSV field strings; refuse duplicates and incomplete groups."""
    rows, groups, seen, origins = [], defaultdict(list), set(), []
    for path in paths:
        path = Path(path)
        origins.append(source_info(path))
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError(f"Unexpected CSV schema: {path}")
            count = 0
            for row in reader:
                count += 1
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"Malformed CSV row: {path}:{reader.line_num}")
                if row["experiment"] not in EXPERIMENTS or row["solver"] not in SOLVERS:
                    raise ValueError(f"Unknown experiment/solver: {path}:{reader.line_num}")
                for key in INTEGERS:
                    if int(row[key]) <= 0:
                        raise ValueError(f"Expected positive {key}: {path}:{reader.line_num}")
                for key in ("runtime_s", "physical_time", "hmin", "volume_error"):
                    if not math.isfinite(float(row[key])):
                        raise ValueError(f"Non-finite {key}: {path}:{reader.line_num}")
                if (float(row["runtime_s"]) <= 0 or float(row["physical_time"]) <= 0
                        or float(row["hmin"]) <= 0 or not 0 <= float(row["volume_error"]) < 1e-10):
                    raise ValueError(f"Invalid runtime/physical checks: {path}:{reader.line_num}")
                key = tuple(row[k] for k in CONFIG)
                sample = (*key, int(row["sample"]))
                if sample in seen:
                    raise ValueError(f"Duplicate sample {sample}; inputs must contain disjoint measurements")
                seen.add(sample)
                groups[key].append(row)
                rows.append(row)
        if not count:
            raise ValueError(f"Empty CSV: {path}")
    if not rows:
        raise ValueError("No samples")
    controls = {tuple(int(r[k]) for k in PROTOCOL) for r in rows}
    if len(controls) != 1:
        raise ValueError("Mixed steps/warm-ups/repetitions; these measurements cannot be combined")
    for key, samples in groups.items():
        repeats = int(samples[0]["repeats"])
        if repeats < 4 or sorted(int(r["sample"]) for r in samples) != list(range(1, repeats + 1)):
            raise ValueError(f"Missing/duplicate repetitions for {key}")
    # Different solvers/resources must advance the same initial problem at each grid.
    times = defaultdict(list)
    for row in rows:
        times[(row["nx"], row["ny"])].append(float(row["physical_time"]))
    for grid, values in times.items():
        if not math.isclose(min(values), max(values), rel_tol=2e-11, abs_tol=2e-12):
            raise ValueError(f"Different final physical times for grid {grid}")
    signatures = [o["hardware"] for o in origins if o["hardware"]]
    if signatures and any(s != signatures[0] for s in signatures[1:]):
        raise ValueError("Different recorded CPU hardware/topology")
    environments = {o["environment"] for o in origins if o["environment"]}
    if len(environments) > 1:
        raise ValueError("Different recorded uenv/view")
    node_counts = {o["nodes"] for o in origins if o["nodes"] is not None}
    if len(node_counts) > 1:
        raise ValueError("Different recorded node counts; keep intra/inter-node results separate")
    return rows, origins



def inclusive_quartiles(values):
    """Same interpolation as statistics.quantiles(n=4, method="inclusive").

    Kept here so Python 3.6/3.7 compute the same statistics as newer Python.
    """
    data = sorted(values)
    if len(data) < 2:
        raise ValueError("At least two values are required for quartiles")
    result = []
    for i in (1, 2, 3):
        j, remainder = divmod(i * (len(data) - 1), 4)
        result.append((data[j] * (4 - remainder) + data[j + 1] * remainder) / 4)
    return result


def load(paths):
    if isinstance(paths, (str, Path)):
        paths = [Path(paths)]
    rows, _ = read_samples(paths)
    return summarize(rows)


def summarize(rows):
    groups = defaultdict(list)
    for original in rows:
        row = dict(original)
        for name in INTEGERS:
            row[name] = int(row[name])
        row["runtime_s"] = float(row["runtime_s"])
        key = tuple(row[k] for k in ("experiment", "solver", "ranks", "threads", "nx", "ny"))
        groups[key].append(row)
    summaries = []
    for rows in groups.values():
        row = rows[0]
        repeats = row["repeats"]
        if repeats < 4 or sorted(r["sample"] for r in rows) != list(range(1, repeats + 1)):
            raise ValueError(f"Missing/duplicate samples for {row['experiment']}, {row['solver']}")
        times = [r["runtime_s"] for r in rows]
        q25, _, q75 = inclusive_quartiles(times)
        summaries.append({**{k: row[k] for k in ("experiment", "solver", "ranks", "threads", "nx", "ny", "steps")},
                          "samples": repeats, "median_s": median(times), "q25_s": q25, "q75_s": q75})
    return summaries


def curves_for(rows, experiment):
    curves = {}
    solvers = [s for s in SOLVERS if any(r["solver"] == s and r["experiment"] == experiment for r in rows)]
    if not solvers:
        raise ValueError(f"No data for {experiment}")
    if experiment != "size" and "serial" in solvers:
        raise ValueError("Serial solver cannot participate in scaling experiments")
    axis = "nx" if experiment == "size" else "threads" if experiment.endswith("threads") else "ranks"
    for solver in solvers:
        points = sorted((r for r in rows if r["experiment"] == experiment and r["solver"] == solver),
                        key=lambda r: r[axis])
        if len(points) < 2 or len({p[axis] for p in points}) != len(points):
            raise ValueError(f"Need at least two distinct points: {experiment}/{solver}")
        if experiment != "size" and points[0][axis] != 1:
            raise ValueError(f"Missing one-worker baseline: {experiment}/{solver}")
        for p in points:
            if experiment == "size" and (p["ranks"], p["threads"], p["nx"]) != (1, 1, p["ny"]):
                raise ValueError("Size comparison requires square grids, 1 rank and 1 thread")
            if experiment.endswith("threads") and p["ranks"] != 1:
                raise ValueError("Thread scaling requires 1 rank")
        if experiment.endswith("mpi") and len({p["threads"] for p in points}) != 1:
            raise ValueError("MPI scaling requires fixed threads per rank")
        if experiment.startswith("strong") and len({(p["nx"], p["ny"]) for p in points}) != 1:
            raise ValueError("Strong scaling requires a fixed global grid")
        if experiment.startswith("weak"):
            cells = points[0]["nx"] * points[0]["ny"]
            if any(p["nx"] * p["ny"] != cells * p[axis] for p in points):
                raise ValueError("Weak scaling requires constant cells per worker")
        curves[solver] = points
    # Every implementation present must have the same problems and resources.
    configs = {tuple((p["ranks"], p["threads"], p["nx"], p["ny"]) for p in points)
               for points in curves.values()}
    if len(configs) != 1:
        raise ValueError(f"Solver configurations do not match: {experiment}")
    return axis, curves
