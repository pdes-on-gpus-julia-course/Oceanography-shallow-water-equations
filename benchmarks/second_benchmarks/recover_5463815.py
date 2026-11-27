"""Temporary recovery plan and strict CSV merger for job 5463815 (stdlib only)."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
ORIGINAL = BASE / 'results' / '5463815' / 'samples.csv'
KEY = ('experiment', 'solver', 'ranks', 'threads', 'nx', 'ny')
CONTROLS = dict(steps=200, warmup_steps=20, warmup_runs=2, repeats=9)


def key(row):
    return tuple(row[k] if k in ('experiment', 'solver') else int(row[k]) for k in KEY)


def weak(workers):
    # Integer factorization, also available on the cluster's Python 3.6.
    a, d = 1, 1
    while d * d <= workers:
        if workers % d == 0:
            a = d
        d += 1
    return 512 * a, 512 * (workers // a)


def expected():
    result = []
    for n in (128, 256, 512, 1024, 2048, 4096):
        result.extend(('size', s, 1, 1, n, n) for s in ('serial', 'base', 'v1'))
    for axis, counts in [('threads', (1, 2, 4, 8, 16, 32, 64, 72)),
                         ('mpi', (1, 2, 4, 8, 16, 32, 64))]:
        for count in counts:
            r, t = (1, count) if axis == 'threads' else (count, 4)
            for solver in ('base', 'v1'):
                for mode in ('strong', 'weak'):
                    nx, ny = (4096, 4096) if mode == 'strong' else weak(count)
                    result.append((mode + '_' + axis, solver, r, t, nx, ny))
    return result


def read(path):
    groups = defaultdict(list)
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        for row in reader:
            if any(int(row[k]) != v for k, v in CONTROLS.items()):
                raise ValueError('Measurement protocol mismatch: ' + str(path))
            if not 1 <= int(row['sample']) <= 9:
                raise ValueError('Invalid sample number')
            for name in ('runtime_s', 'physical_time', 'hmin', 'volume_error'):
                if not math.isfinite(float(row[name])):
                    raise ValueError('Nonfinite diagnostic: ' + name)
            if (float(row['runtime_s']) <= 0 or float(row['hmin']) <= 0
                    or not 0 <= float(row['volume_error']) < 1e-10):
                raise ValueError('Invalid runtime/depth/volume drift')
            groups[key(row)].append(row)
    for rows in groups.values():
        samples = [int(row['sample']) for row in rows]
        if len(samples) != len(set(samples)):
            raise ValueError('Duplicate samples in ' + str(path))
    if set(groups) - set(expected()):
        raise ValueError('Unexpected configuration in ' + str(path))
    return fields, groups


def complete(rows):
    return sorted(int(r['sample']) for r in rows) == list(range(1, 10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    plan = sub.add_parser('plan')
    plan.add_argument('--group', type=int, choices=range(11))
    merge = sub.add_parser('merge')
    merge.add_argument('csv', type=Path, nargs='+', help='Recovery CSV files only')
    merge.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.command is None:
        parser.error('Choose plan or merge')
    fields, old = read(ORIGINAL)
    missing = [k for k in expected() if not complete(old.get(k, []))]
    # Freeze the recovery boundary; never silently schedule a different campaign.
    partial = ('strong_threads', 'v1', 1, 16, 4096, 4096)
    if (len(old) != 37 or sum(map(len, old.values())) != 326
            or len(missing) != 42
            or sorted(int(r['sample']) for r in old.get(partial, [])) != [1, 2]):
        raise ValueError('Original CSV differs from the inspected job; re-plan recovery')
    if args.command == 'plan':
        for k in missing:
            experiment, solver, ranks, threads, nx, ny = k
            group = ((16, 32, 64, 72).index(threads) if experiment.endswith('threads')
                     else 4 + (1, 2, 4, 8, 16, 32, 64).index(ranks))
            if args.group is None or args.group == group:
                print(solver, experiment, nx, ny, ranks, threads, sep='\t')
        return
    recovered, provenance = {}, {}
    for path in args.csv:
        new_fields, groups = read(path)
        if new_fields != fields:
            raise ValueError('CSV header mismatch: ' + str(path))
        for k, rows in groups.items():
            if k not in missing or k in recovered or not complete(rows):
                raise ValueError('Unexpected, duplicate or incomplete recovery point: ' + str(k))
            recovered[k] = rows
            provenance[k] = str(path)
    if set(recovered) != set(missing):
        raise ValueError('Still missing configurations: ' + str(set(missing) - set(recovered)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    provenance_path = args.out.with_suffix('.provenance.csv')
    if args.out.exists() or provenance_path.exists():
        raise ValueError('Output already exists; choose a fresh output path')
    with args.out.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for k in expected():
            rows = recovered[k] if k in recovered else old[k]
            writer.writerows(sorted(rows, key=lambda r: int(r['sample'])))
    with provenance_path.open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow((*KEY, 'source_csv'))
        for k in expected():
            writer.writerow((*k, provenance.get(k, str(ORIGINAL))))
    print('Saved 78 configurations / 702 samples:', args.out)


if __name__ == '__main__':
    main()

