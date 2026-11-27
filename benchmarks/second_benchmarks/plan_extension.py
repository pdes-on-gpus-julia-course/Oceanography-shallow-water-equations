"""Plan only missing solver cases, copying resources and protocol from measured CSVs."""
import argparse
import csv
import json
from pathlib import Path

from benchmark_data import CONFIG, EXPERIMENTS, PROTOCOL, SOLVERS, read_samples


def plan(paths, solver="v2", template="v1", experiments=EXPERIMENTS):
    if solver == template or solver == "serial":
        raise ValueError("Target must be a parallel solver different from the template")
    rows, origins = read_samples(paths)
    configs = {tuple(r[k] for k in CONFIG): r for r in rows}
    cases = []
    for experiment in experiments:
        reference = [r for k, r in configs.items()
                     if r["solver"] == template and r["experiment"] == experiment]
        if not reference:
            raise ValueError(f"No template cases for {experiment}/{template}")
        for row in sorted(reference, key=lambda r: tuple(int(r[k]) for k in ("ranks", "threads", "nx", "ny"))):
            target = {**row, "solver": solver}
            if tuple(target[k] for k in CONFIG) not in configs:
                cases.append({k: target[k] for k in ("solver", "experiment", "nx", "ny", "ranks", "threads", *PROTOCOL)})
    return cases, origins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+")
    parser.add_argument("--solver", choices=SOLVERS, default="v2")
    parser.add_argument("--template", choices=SOLVERS, default="v1")
    parser.add_argument("--experiments", choices=EXPERIMENTS, nargs="+", default=EXPERIMENTS)
    parser.add_argument("--out", type=Path, required=True, help="New cases.tsv file")
    args = parser.parse_args()
    cases, origins = plan(args.csv, args.solver, args.template, args.experiments)
    manifest = Path(str(args.out) + ".json")
    if args.out.exists() or manifest.exists():
        raise FileExistsError("Plan already exists; choose a fresh output")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ("solver", "experiment", "nx", "ny", "ranks", "threads", *PROTOCOL)
    with args.out.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    with manifest.open("x") as handle:
        json.dump({"solver": args.solver, "template": args.template, "sources": origins,
                   "experiments": list(args.experiments), "cases": cases}, handle, indent=2)
        handle.write("\n")
    print(f"Planned {len(cases)} missing configurations -> {args.out}")


if __name__ == "__main__":
    main()
