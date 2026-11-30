"""Benchmark planning and CSV statistics. Python 3.6+, standard library only."""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = ROOT / "results" / "5469044" / "samples.csv"
EXPERIMENTS = ("size", "strong_threads", "strong_mpi", "weak_threads", "weak_mpi")
SOLVERS = ("serial", "base", "v1", "cpu_v2", "gpu_v2", "v2")
DEFAULT_SOLVERS = ("serial", "base", "v1", "cpu_v2")
SOLVER_ALIASES = {"xpu": "base", "xpu_v1": "v1", "xpu_v2": "v2",
                  "cpu": "cpu_v2", "gpu": "gpu_v2"}
CASES = ("circular_dam_break", "planar_dam_break", "lake_rest")
LEGACY_FIELDS = ("experiment", "solver", "ranks", "threads", "nx", "ny", "steps",
                 "warmup_steps", "warmup_runs", "repeats", "sample",
                 "runtime_s", "physical_time", "hmin", "volume_error")
EXTRA_FIELDS = ("use_mpi", "hide_communication", "bw_x", "bw_y", "case",
                "base_nx", "base_ny", "cfl", "lx", "ly")
PRE_BACKEND_FIELDS = LEGACY_FIELDS + EXTRA_FIELDS
FIELDS = PRE_BACKEND_FIELDS + ("backend", "gpus")
PROTOCOL = ("steps", "warmup_steps", "warmup_runs", "repeats")
# A series may vary workers/grid, but never mix hiding, physics or protocol.
SERIES = ("solver", "backend", "use_mpi", "hide_communication", "bw_x", "bw_y", "case", "cfl", "lx", "ly") + PROTOCOL
CONFIG = ("experiment", "ranks", "threads", "nx", "ny", "base_nx", "base_ny") + SERIES
PLAN_FIELDS = ("solver", "experiment", "nx", "ny", "ranks", "threads") + PROTOCOL + EXTRA_FIELDS + ("backend", "gpus", "uenv", "view")
DEFAULT_N = (128, 256, 512, 1024, 2048, 4096)
DEFAULT_THREADS = (1, 2, 4, 8, 16, 32, 64, 72)
DEFAULT_RANKS = (1, 2, 4, 8, 16, 32, 64)


def solver_name(value):
    value = value.lower()
    value = SOLVER_ALIASES.get(value, value)
    if value not in SOLVERS:
        raise argparse.ArgumentTypeError("Unknown solver: {}".format(value))
    return value


def factors(workers):
    x = math.isqrt(workers) if hasattr(math, "isqrt") else int(math.sqrt(workers))
    while workers % x:
        x -= 1
    return x, workers // x


def weak_grid(nx, ny, workers, shape="balanced"):
    x, y = factors(workers) if shape == "balanced" else ((workers, 1) if shape == "x" else (1, workers))
    return nx * x, ny * y


def parse_bool(value):
    if str(value).lower() not in ("true", "false"):
        raise ValueError("Expected true or false, got {}".format(value))
    return str(value).lower() == "true"


def normalize(row):
    row = dict(row)
    solver = row["solver"] = solver_name(row["solver"])
    worker = int(row["threads"] if row["experiment"].endswith("threads") else row["ranks"])
    fx, fy = factors(worker) if row["experiment"].startswith("weak") else (1, 1)
    defaults = dict(backend="cpu", gpus="0",
                    use_mpi=str(solver != "serial").lower(), hide_communication="false",
                    bw_x=str(8 if solver == "base" else (0 if solver == "serial" else 2)),
                    bw_y=str(0 if solver == "serial" else 2), case="circular_dam_break",
                    base_nx=str(int(row["nx"]) // fx), base_ny=str(int(row["ny"]) // fy),
                    cfl="0.5", lx="20.0", ly="20.0")
    for key, value in defaults.items():
        row.setdefault(key, value)
    # Canonical textual types prevent 1 / 01 and true / True becoming two groups.
    for key in ("ranks", "threads", "nx", "ny", "sample", "base_nx", "base_ny", "bw_x", "bw_y", "gpus") + PROTOCOL:
        row[key] = str(int(row[key]))
    for key in ("use_mpi", "hide_communication"):
        row[key] = str(parse_bool(row[key])).lower()
    for key in ("cfl", "lx", "ly"):
        row[key] = str(float(row[key]))
    return row


def read_samples(paths):
    """Accept 27-column CPU/CUDA and historical 15/25-column CPU CSVs. No sidecars."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    rows, groups, seen = [], defaultdict(list), set()
    for path in paths:
        with Path(path).open(newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) not in (LEGACY_FIELDS, PRE_BACKEND_FIELDS, FIELDS):
                raise ValueError("Unexpected CSV header: {}".format(path))
            for raw in reader:
                if None in raw or any(v is None for v in raw.values()):
                    raise ValueError("Incomplete CSV row in {}".format(path))
                row = normalize(raw)
                if row["solver"] not in SOLVERS or row["experiment"] not in EXPERIMENTS or row["case"] not in CASES:
                    raise ValueError("Unknown solver, experiment or case")
                if row["backend"] not in ("cpu", "gpu"):
                    raise ValueError("Unknown backend")
                if int(row["gpus"]) != (int(row["ranks"]) if row["backend"] == "gpu" else 0):
                    raise ValueError("GPU measurements require one GPU per rank; CPU measurements use zero GPUs")
                if row["solver"] in ("serial", "cpu_v2") and row["backend"] != "cpu":
                    raise ValueError("Serial/CPU_v2 require the CPU backend")
                if row["solver"] == "gpu_v2" and (row["backend"] != "gpu" or parse_bool(row["hide_communication"])):
                    raise ValueError("GPU_v2 requires CUDA without communication hiding")
                for key in ("ranks", "threads", "nx", "ny", "sample", "base_nx", "base_ny", "steps"):
                    if int(row[key]) <= 0:
                        raise ValueError("Expected positive {}".format(key))
                if any(int(row[k]) < 0 for k in ("bw_x", "bw_y", "warmup_steps", "warmup_runs")) or int(row["repeats"]) < 4:
                    raise ValueError("Invalid warm-up, boundary width or repetition count")
                for key in ("runtime_s", "physical_time", "hmin", "cfl", "lx", "ly"):
                    if not math.isfinite(float(row[key])) or float(row[key]) <= 0:
                        raise ValueError("Expected finite positive {}".format(key))
                drift = float(row["volume_error"])
                if not math.isfinite(drift) or not 0 <= drift < 1e-10:
                    raise ValueError("Invalid volume drift")
                key = tuple(row[k] for k in CONFIG)
                sample = key + (row["sample"],)
                if sample in seen:
                    raise ValueError("Duplicate sample for {}".format(key))
                seen.add(sample)
                groups[key].append(row)
                rows.append(row)
    if not rows:
        raise ValueError("Empty CSV")
    contexts = {tuple(r[k] for k in ("case", "cfl", "lx", "ly") + PROTOCOL) for r in rows}
    if len(contexts) != 1:
        raise ValueError("Mixed physics/protocol: plot each campaign separately")
    for key, values in groups.items():
        repeats = int(values[0]["repeats"])
        if sorted(int(r["sample"]) for r in values) != list(range(1, repeats + 1)):
            raise ValueError("Missing repetitions for {}".format(key))
    # Solver/MPI/hiding variations on the same physical problem must agree.
    times = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("nx", "ny", "case", "cfl", "lx", "ly", "steps", "warmup_steps"))
        times[key].append(float(row["physical_time"]))
    for key, values in times.items():
        if not math.isclose(min(values), max(values), rel_tol=2e-11, abs_tol=2e-12):
            raise ValueError("Different physical times for {}".format(key))
    return rows


def inclusive_quartiles(values):
    data = sorted(values)
    result = []
    for i in (1, 2, 3):
        j, remainder = divmod(i * (len(data) - 1), 4)
        result.append((data[j] * (4 - remainder) + data[j + 1] * remainder) / 4)
    return result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in CONFIG)].append(row)
    summary = []
    integers = ("ranks", "threads", "nx", "ny", "base_nx", "base_ny", "bw_x", "bw_y") + PROTOCOL
    for values in groups.values():
        first = values[0]
        item = {k: first[k] for k in CONFIG}
        item["gpus"] = int(first["gpus"])
        for key in integers:
            item[key] = int(item[key])
        for key in ("use_mpi", "hide_communication"):
            item[key] = parse_bool(item[key])
        for key in ("cfl", "lx", "ly"):
            item[key] = float(item[key])
        times = [float(r["runtime_s"]) for r in values]
        q25, _, q75 = inclusive_quartiles(times)
        item.update(samples=len(values), median_s=median(times), q25_s=q25, q75_s=q75)
        summary.append(item)
    return summary


def load(paths):
    return summarize(read_samples(paths))


def series_key(row):
    return tuple(row[k] for k in SERIES)


def physics_key(row):
    return tuple(row[k] for k in ("case", "cfl", "lx", "ly") + PROTOCOL)


def serial_comparisons(rows, mode, threads_per_rank=None):
    """Use only measured matching grids, physics and protocol."""
    if mode not in ("threads", "mpi"):
        raise ValueError("Expected threads or mpi")
    serial = {(r["nx"], r["ny"], physics_key(r)): r for r in rows if r["solver"] == "serial"}
    mpi_threads = {(r["backend"], r["threads"]) for r in rows
                   if r["experiment"].endswith("_mpi") and r["use_mpi"]}
    if threads_per_rank is not None:
        mpi_threads = {pair for pair in mpi_threads if pair[1] == threads_per_rank}
    priorities = (("size", "strong_threads", "weak_threads", "strong_mpi", "weak_mpi") if mode == "threads"
                  else ("strong_mpi", "weak_mpi", "strong_threads", "weak_threads", "size"))
    selected = {}
    for experiment in priorities:
        for row in rows:
            if row["experiment"] != experiment or row["solver"] == "serial":
                continue
            if mode == "threads" and (row["ranks"] != 1 or row["backend"] != "cpu"):
                continue
            if mode == "mpi" and ((row["backend"], row["threads"]) not in mpi_threads or not row["use_mpi"]):
                continue
            key = (row["nx"], row["ny"], physics_key(row))
            if key not in serial:
                continue
            identity = series_key(row) + (row["nx"], row["ny"], row["ranks"], row["threads"])
            if identity in selected:
                continue
            reference = serial[key]
            item = dict(row)
            item.update(serial_median_s=reference["median_s"],
                        speedup=reference["median_s"] / row["median_s"],
                        speedup_low=reference["median_s"] / row["q75_s"],
                        speedup_high=reference["median_s"] / row["q25_s"])
            selected[identity] = item
    return list(selected.values())


def positive(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def nonnegative(value):
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer")
    return parsed


def positive_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive number")
    return parsed


def expand_experiments(names):
    aliases = {"all": EXPERIMENTS, "strong": ("strong_threads", "strong_mpi"),
               "weak": ("weak_threads", "weak_mpi")}
    result = []
    for name in names:
        for experiment in aliases.get(name, (name,)):
            if experiment not in EXPERIMENTS:
                raise ValueError("Unknown experiment: {}".format(name))
            if experiment not in result:
                result.append(experiment)
    return result


def grid_pairs(nx, ny, mode):
    nx = list(nx)
    ny = list(ny if ny is not None else nx)
    if len(set(nx)) != len(nx) or len(set(ny)) != len(ny):
        raise ValueError("Grid lists must not contain duplicates")
    if mode == "product":
        return [(x, y) for x in nx for y in ny]
    if len(nx) == 1:
        nx = nx * len(ny)
    if len(ny) == 1:
        ny = ny * len(nx)
    if len(nx) != len(ny):
        raise ValueError("Paired --nx/--ny lists need equal lengths, or one fixed dimension")
    return list(zip(nx, ny))


def case_error(case):
    nx, ny, ranks = case["nx"], case["ny"], case["ranks"]
    if min(nx, ny) < 3:
        return "Each global dimension must be at least 3"
    if case["solver"] == "serial":
        return None
    if case["solver"] == "gpu_v2" and case["hide_communication"]:
        return "GPU_v2 does not support communication hiding"
    mpi, hide = case["use_mpi"], case["hide_communication"]
    bx, by = case["bw_x"], case["bw_y"]
    if not mpi and ranks != 1:
        return "--no-mpi requires one rank"
    if hide and not mpi:
        return "Communication hiding requires MPI"
    if case["solver"] == "base":
        if bx < 1 or by < 2:
            return "Base requires boundary widths >= (1,2)"
        owned_y = ny // ranks if mpi else ny
        if mpi and (ny % ranks or owned_y < 2):
            return "Base requires ny divisible by ranks and >=2 owned rows"
        if hide and not (nx > 2 * bx and owned_y + 1 > 2 * by):
            return "Base block too small for communication hiding"
    elif mpi:
        py, px = factors(ranks)  # MPI.Dims_create balances dims with Px >= Py.
        owned_x, owned_y = nx // px, ny // py
        if min(owned_x, owned_y) < 3:
            return "Cartesian MPI requires >=3 owned cells in each direction"
        if hide and (min(bx, by) < 2 or owned_x < 2 * bx or owned_y < 2 * by):
            return "Cartesian block too small for the requested boundary widths"
    return None


def make_plan(args):
    experiments = expand_experiments(args.experiments)
    if args.solvers is None:
        args.solvers = list(DEFAULT_SOLVERS if args.backend == "cpu" else
                            (("serial", "base", "v1", "gpu_v2") if args.backend == "gpu" else
                             ("serial", "base", "v1", "cpu_v2", "gpu_v2")))
    for values in (args.threads, args.ranks or (), args.solvers):
        if len(set(values)) != len(values):
            raise ValueError("Solver/worker lists must not contain duplicates")
    if args.repeats < 4:
        raise ValueError("--repeats must be >=4")
    if not args.mpi and any(e.endswith("_mpi") for e in experiments):
        raise ValueError("MPI sweeps require --mpi; use thread sweeps with --no-mpi")
    if not args.mpi and args.hide_communication != "off":
        raise ValueError("--hide-communication requires --mpi")
    if any(not value or any(c in value for c in "\t\r\n") for value in (args.uenv, args.view)):
        raise ValueError("--uenv and --view must be nonempty single-line names")
    size_grids = grid_pairs(args.nx or DEFAULT_N, args.ny, args.grid_mode)
    strong_nx = args.strong_nx or args.nx or (4096,)
    strong_ny = args.strong_ny if args.strong_ny is not None else (args.ny if args.strong_nx is None else None)
    strong_grids = grid_pairs(strong_nx, strong_ny, args.grid_mode)
    weak_grids = grid_pairs(args.weak_nx, args.weak_ny, args.grid_mode)
    hide_modes = (False, True) if args.hide_communication == "both" else (args.hide_communication == "on",)
    cases, skipped = [], []
    seen = set()

    def add(solver, backend, experiment, nx, ny, ranks, threads, base_nx, base_ny, hidden=False):
        widths = args.boundary_width or ((8, 2) if solver == "base" else (2, 2))
        item = dict(solver=solver, experiment=experiment, nx=nx, ny=ny, ranks=ranks, threads=threads,
                    steps=args.steps, warmup_steps=args.warmup_steps, warmup_runs=args.warmup_runs,
                    repeats=args.repeats, use_mpi=args.mpi and solver != "serial",
                    hide_communication=hidden, bw_x=widths[0] if solver != "serial" else 0,
                    bw_y=widths[1] if solver != "serial" else 0, case=args.case,
                    base_nx=base_nx, base_ny=base_ny, cfl=args.cfl, lx=args.lx, ly=args.ly,
                    backend=backend, gpus=ranks if backend == "gpu" else 0,
                    uenv=args.uenv, view=args.view)
        key = tuple(item[k] for k in PLAN_FIELDS)
        if key in seen:
            return
        error = case_error(item)
        if error:
            message = "{} [{}] {} {}x{} ranks={} threads={}: {}".format(solver, backend, experiment, nx, ny, ranks, threads, error)
            if args.skip_invalid:
                skipped.append(message)
                return
            raise ValueError(message)
        seen.add(key)
        cases.append(item)

    def backends(solver):
        if solver in ("serial", "cpu_v2"):
            return ("cpu",)
        if solver == "gpu_v2":
            return ("gpu",)
        return ("cpu", "gpu") if args.backend == "both" else (args.backend,)

    def hiding(solver):
        if solver == "serial":
            return (False,)
        # A mixed campaign may measure hiding on xPU and the ordinary GPU_v2 path.
        if solver == "gpu_v2" and args.hide_communication == "both":
            skipped.append("gpu_v2: hiding=on unsupported; keeping hiding=off")
            return (False,)
        return hide_modes

    modes = [(s, b) for s in args.solvers for b in backends(s)]
    solver_hiding = {s: hiding(s) for s in args.solvers}
    if "size" in experiments:
        for nx, ny in size_grids:
            for solver, backend in modes:
                for hidden in solver_hiding[solver]:
                    add(solver, backend, "size", nx, ny, 1, 1, nx, ny, hidden)
    for experiment in experiments:
        if experiment == "size":
            continue
        thread_axis = experiment.endswith("threads")
        for solver, backend in modes:
            if solver == "serial":
                continue
            if thread_axis and backend == "gpu":
                skipped.append("{} [{}]: {} omitted; use MPI sweeps for GPU scaling".format(solver, backend, experiment))
                continue
            workers = args.threads if thread_axis else (args.ranks or ((1, 2, 4) if backend == "gpu" else DEFAULT_RANKS))
            for base_nx, base_ny in (weak_grids if experiment.startswith("weak") else strong_grids):
                for worker in workers:
                    nx, ny = (weak_grid(base_nx, base_ny, worker, args.weak_shape)
                              if experiment.startswith("weak") else (base_nx, base_ny))
                    for hidden in solver_hiding[solver]:
                        add(solver, backend, experiment, nx, ny, 1 if thread_axis else worker,
                            worker if thread_axis else (args.gpu_threads_per_rank if backend == "gpu" else args.threads_per_rank),
                            base_nx, base_ny, hidden)
    if args.serial_baseline:
        grids = list(dict.fromkeys((c["nx"], c["ny"]) for c in cases))
        for nx, ny in grids:
            add("serial", "cpu", "size", nx, ny, 1, 1, nx, ny)
    if not cases:
        raise ValueError("No benchmark cases selected")
    return cases, skipped


def plan_parser(subparsers):
    parser = subparsers.add_parser("plan", help="Build a campaign from flags; no previous results needed")
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS + ("all", "strong", "weak"), default=["all"])
    parser.add_argument("--solvers", type=solver_name, nargs="+", choices=SOLVERS,
                        help="Default: serial xpu xpu_v1 + CPU_v2/GPU_v2 according to --backend. Aliases: xpu/base, xpu_v1/v1, xpu_v2/v2, cpu, gpu")
    parser.add_argument("--backend", choices=("cpu", "gpu", "both"), default="cpu",
                        help="Backend for xPU solvers; serial/CPU_v2 always use CPU, GPU_v2 always uses CUDA")
    parser.add_argument("--threads", type=positive, nargs="+", default=list(DEFAULT_THREADS))
    parser.add_argument("--ranks", type=positive, nargs="+", help="MPI ranks; default CPU 1..64, GPU 1 2 4 (one GPU/rank)")
    parser.add_argument("--threads-per-rank", type=positive, default=4)
    parser.add_argument("--gpu-threads-per-rank", type=positive, default=1, help="Host threads per GPU rank in MPI sweeps")
    parser.add_argument("--nx", type=positive, nargs="+", help="Size/strong grid columns; default size 128..4096, strong 4096")
    parser.add_argument("--ny", type=positive, nargs="+", help="Size/strong rows; omitted means square grids")
    parser.add_argument("--strong-nx", type=positive, nargs="+", help="Override --nx for strong scaling")
    parser.add_argument("--strong-ny", type=positive, nargs="+")
    parser.add_argument("--weak-nx", type=positive, nargs="+", default=[512], help="Weak base grid columns per worker")
    parser.add_argument("--weak-ny", type=positive, nargs="+")
    parser.add_argument("--grid-mode", choices=("paired", "product"), default="paired")
    parser.add_argument("--weak-shape", choices=("balanced", "x", "y"), default="balanced")
    parser.add_argument("--hide-communication", nargs="?", const="on", choices=("off", "on", "both"), default="off")
    parser.add_argument("--no-hide-communication", dest="hide_communication", action="store_const", const="off")
    parser.add_argument("--boundary-width", type=positive, nargs=2, metavar=("BX", "BY"))
    parser.add_argument("--mpi", dest="mpi", action="store_true", default=True)
    parser.add_argument("--no-mpi", dest="mpi", action="store_false")
    parser.add_argument("--serial-baseline", action="store_true", help="Also measure serial for every global grid used")
    parser.add_argument("--steps", type=positive, default=200)
    parser.add_argument("--warmup-steps", type=nonnegative, default=20)
    parser.add_argument("--warmup-runs", type=nonnegative, default=2)
    parser.add_argument("--repeats", type=positive, default=9)
    parser.add_argument("--case", choices=CASES, default="circular_dam_break")
    parser.add_argument("--cfl", type=positive_float, default=0.5)
    parser.add_argument("--lx", type=positive_float, default=20.0)
    parser.add_argument("--ly", type=positive_float, default=20.0)
    parser.add_argument("--uenv", default="julia/26.3:v1")
    parser.add_argument("--view", default="juliaup")
    parser.add_argument("--skip-invalid", action="store_true", help="Explicitly skip invalid decompositions, listing the reasons")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without writing files or running Julia")
    parser.add_argument("--out", type=Path, help="cases.tsv destination (launcher sets this)")
    return parser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    planning = plan_parser(commands)
    validating = commands.add_parser("validate", help="Validate any complete CSV; no JSON required")
    validating.add_argument("csv", type=Path, nargs="?", default=DEFAULT_CSV)
    args = parser.parse_args()
    if args.command == "plan":
        try:
            cases, skipped = make_plan(args)
        except ValueError as error:
            planning.error(str(error))
        for message in skipped:
            print("SKIPPED: " + message, file=sys.stderr)
        if args.dry_run:
            writer = csv.DictWriter(sys.stdout, fieldnames=PLAN_FIELDS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(cases)
            print("Planned {} configurations; {} skipped".format(len(cases), len(skipped)), file=sys.stderr)
        else:
            if args.out is None:
                planning.error("Use --out or --dry-run")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=PLAN_FIELDS, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                for item in cases:
                    writer.writerow({k: str(v).lower() if isinstance(v, bool) else v for k, v in item.items()})
            print("Planned {} configurations -> {}".format(len(cases), args.out))
    elif args.command == "validate":
        rows = read_samples(args.csv)
        print("Valid: {} samples, {} configurations".format(len(rows), len(summarize(rows))))
    else:
        parser.error("Choose plan or validate")


if __name__ == "__main__":
    main()
