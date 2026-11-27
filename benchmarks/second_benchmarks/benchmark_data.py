"""Shared CSV validation and provenance; requires only Python's standard library."""
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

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
