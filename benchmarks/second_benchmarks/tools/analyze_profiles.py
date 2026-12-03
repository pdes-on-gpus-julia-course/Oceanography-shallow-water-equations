"""Rebuild compact evidence from the 16 retained base-solver Nsight reports.

Needs Nsight Systems only when SQLite exports are not cached. The presentation
plotter uses the resulting CSVs and needs only Matplotlib. Raw evidence is never
modified; exports stay in ignored results/.cache/.
"""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import shutil
import sqlite3
import statistics
import subprocess

BENCH = Path(__file__).resolve().parents[1]
REPORTS = BENCH / "results/profiling/reports"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def merge(intervals):
    result = []
    for a, b in sorted((a, b) for a, b in intervals if a is not None and b is not None and b > a):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def intersection(a, b):
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def find_nsys():
    configured = os.environ.get("SWE_NSYS") or shutil.which("nsys")
    if configured:
        return configured
    matches = sorted(Path("C:/Program Files/NVIDIA Corporation").glob("Nsight Systems */target-windows-x64/nsys.exe"))
    return str(matches[-1]) if matches else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite-dir", type=Path, default=BENCH / "results/.cache/profiles")
    parser.add_argument("--nsys", default=find_nsys(), help="nsys executable, required for missing exports")
    args = parser.parse_args()
    args.sqlite_dir.mkdir(parents=True, exist_ok=True)
    out = BENCH / "results/profiling"
    out.mkdir(parents=True, exist_ok=True)
    summary, timeline, warnings = [], [], Counter()
    for case in range(1, 5):
        for rank in range(4):
            stem = "trace-{}-{}".format(case, rank)
            database = args.sqlite_dir / (stem + ".sqlite")
            if not database.is_file():
                if not args.nsys:
                    parser.error("Install Nsight Systems or pass --nsys PATH to export the reports")
                report = REPORTS / (stem + ".nsys-rep")
                if not report.is_file():
                    parser.error("Missing original report: " + str(report))
                subprocess.run([args.nsys, "export", "--quiet=true", "--type=sqlite",
                                "--output=" + str(database), str(report)], check=True)
            with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as con:
                actual_rank = con.execute("SELECT rank FROM MPI_RANKS").fetchone()[0]
                if actual_rank != rank:
                    raise ValueError("Wrong rank in " + str(database))
                reductions = con.execute("SELECT start,end FROM MPI_COLLECTIVES_EVENTS WHERE textId IN "
                    "(SELECT id FROM StringIds WHERE value='MPI_Allreduce') ORDER BY start").fetchall()
                kernels = con.execute("SELECT start,end,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
                if len(reductions) != 200 or len(kernels) != (2400 if case % 2 else 4000):
                    raise ValueError("Unexpected captured operation counts: " + stem)
                p2p = con.execute("SELECT start,end FROM MPI_P2P_EVENTS").fetchall()
                waits = con.execute("SELECT start,end FROM MPI_START_WAIT_EVENTS").fetchall()
                for severity, text in con.execute("SELECT severity,text FROM DIAGNOSTIC_EVENT WHERE severity>1"):
                    warnings[severity, text] += 1
            streams = Counter(stream for _, _, stream in kernels)
            main_stream = streams.most_common(1)[0][0]
            other = set(streams) - {main_stream}
            interior_stream = max(other, key=lambda s: sum(b-a for a,b,stream in kernels if stream == s)) if other else None
            lo, hi = reductions[0][1], reductions[-1][1]
            def clip(intervals):
                return [(max(lo,a), min(hi,b)) for a,b in intervals
                        if a is not None and b is not None and a < hi and b > lo]
            gpu = merge(clip([(a,b) for a,b,_ in kernels]))
            interior = merge(clip([(a,b) for a,b,s in kernels if s == interior_stream]))
            halo = merge(clip(p2p + waits))
            cycle_ns = [b[1]-a[1] for a,b in zip(reductions,reductions[1:])]
            summary.append(dict(case=case, nx=1024 if case <= 2 else 8192, hiding=case % 2 == 0,
                rank=rank, captured_steps=200, kernel_count=len(kernels), kernel_streams=len(streams),
                steady_cycles=199, profiled_cycle_mean_ms=(hi-lo)/199e6,
                profiled_cycle_median_ms=statistics.median(cycle_ns)/1e6,
                gpu_busy_ms_per_cycle=sum(b-a for a,b in gpu)/199e6,
                kernel_halo_host_overlap_ms_per_cycle=intersection(gpu,halo)/199e6,
                interior_halo_host_overlap_ms_per_cycle=intersection(interior,halo)/199e6))
            if rank == 0:
                median = statistics.median(cycle_ns)
                chosen = min(range(len(cycle_ns)), key=lambda i: abs(cycle_ns[i]-median))
                begin, end = reductions[chosen][1], reductions[chosen+1][1]
                lanes = {
                    "GPU main": [(a,b) for a,b,s in kernels if s == main_stream],
                    "GPU boundary": [(a,b) for a,b,s in kernels if s not in (main_stream,interior_stream)],
                    "GPU interior": [(a,b) for a,b,s in kernels if s == interior_stream],
                    "MPI halo calls": merge(p2p + waits),
                    "MPI CFL": reductions,
                }
                for lane, intervals in lanes.items():
                    for a,b in intervals:
                        if a is not None and b is not None and a < end and b > begin:
                            timeline.append(dict(case=case, nx=1024 if case<=2 else 8192,
                                hiding=case%2==0, rank=rank, cycle=chosen+1, lane=lane,
                                start_ms=(max(a,begin)-begin)/1e6,
                                duration_ms=(min(b,end)-max(a,begin))/1e6,
                                cycle_duration_ms=(end-begin)/1e6))
    write_csv(out / "trace_summary.csv", summary)
    write_csv(out / "timeline.csv", timeline)
    write_csv(out / "warnings.csv", [dict(severity=s, reports=n, message=t) for (s,t),n in warnings.items()])
    print("Validated 16 reports; saved three compact CSVs in", out)


if __name__ == "__main__":
    main()
