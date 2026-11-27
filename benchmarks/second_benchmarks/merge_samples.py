"""Create a new combined CSV and provenance file without replacing any input."""
import argparse
import csv
import json
from pathlib import Path

from benchmark_data import FIELDS, read_samples
from plot import EXPERIMENTS, curves_for, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, origins = read_samples(args.csv)
    # Ensure the combined data can produce all five comparison plots.
    summary = summarize(rows)
    for experiment in EXPERIMENTS:
        curves_for(summary, experiment)
    sidecar = Path(str(args.out) + ".provenance.json")
    if args.out.exists() or sidecar.exists():
        raise FileExistsError("Destination already exists; choose a new CSV")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with sidecar.open("x") as handle:
        json.dump({"sources": origins, "rows": len(rows),
                   "hardware": next((o["hardware"] for o in origins if o["hardware"]), {}),
                   "environment": next((o["environment"] for o in origins if o["environment"]), None),
                   "nodes": next((o["nodes"] for o in origins if o["nodes"] is not None), None)}, handle, indent=2)
        handle.write("\n")
    print(f"Saved {len(rows)} samples -> {args.out}; originals unchanged")


if __name__ == "__main__":
    main()
