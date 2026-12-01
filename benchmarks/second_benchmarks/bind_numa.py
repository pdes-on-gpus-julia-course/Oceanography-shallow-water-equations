"""Restrict each worker to the requested cores within its Slurm CPU mask."""
import os
import sys
from pathlib import Path

threads = int(sys.argv[1])
allowed = os.sched_getaffinity(0)
for node in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
    available = sorted(int(p.name[3:]) for p in node.glob("cpu[0-9]*")
                       if int(p.name[3:]) in allowed)
    if len(available) >= threads:
        chosen = available[:threads]
        os.sched_setaffinity(0, chosen)
        if os.sched_getaffinity(0) != set(chosen):
            raise RuntimeError("Rank binding failed")
        print("placement host={} local_rank={} numa={} cores={}".format(
            os.uname().nodename, os.environ["SLURM_LOCALID"], node.name, chosen), flush=True)
        os.execvp(sys.argv[2], sys.argv[2:])
raise RuntimeError("No NUMA domain fits {} threads in Slurm mask {}".format(threads, sorted(allowed)))
