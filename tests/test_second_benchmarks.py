"""Data-tool checks only: no Julia, Slurm or performance measurements.

V2 fixtures below are synthetic copies used only in temporary directories.
They must never be presented as measured v2 results.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "benchmarks" / "second_benchmarks"
sys.path.insert(0, str(TOOLS))
from benchmark_data import CONFIG, EXPERIMENTS, FIELDS, curves_for, digest, inclusive_quartiles, load, read_samples
from plan_extension import plan

HISTORICAL = TOOLS / "results" / "5463815" / "samples.csv"


class BenchmarkDataTests(unittest.TestCase):
    def setUp(self):
        self.original_hash = digest(HISTORICAL)
        self.temporary = tempfile.TemporaryDirectory(prefix="synthetic-benchmark-tools-")
        self.folder = Path(self.temporary.name)
        self.rows, _ = read_samples([HISTORICAL])
        self.synthetic_v2 = [{**r, "solver": "v2"} for r in self.rows if r["solver"] == "v1"]

    def tearDown(self):
        self.temporary.cleanup()
        self.assertEqual(digest(HISTORICAL), self.original_hash)

    def write_fixture(self, rows, name="synthetic-v2.csv"):
        path = self.folder / name
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_historical_medians_and_plan(self):
        cases, _ = plan([HISTORICAL])
        self.assertEqual(len(cases), 36)
        self.assertEqual({r["solver"] for r in cases}, {"v2"})
        self.assertEqual({tuple(r[k] for k in ("steps", "warmup_steps", "warmup_runs", "repeats")) for r in cases},
                         {("200", "20", "2", "9")})
        with (HISTORICAL.parent / "plots" / "summary.csv").open() as handle:
            expected = list(csv.DictReader(handle))
        actual = {tuple(str(r[k]) for k in CONFIG): r for r in load(HISTORICAL)}
        for row in expected:
            self.assertEqual(actual[tuple(row[k] for k in CONFIG)]["median_s"], float(row["median_s"]))

    def test_skip_completed_cases(self):
        thread_rows = [r for r in self.synthetic_v2 if r["experiment"].endswith("threads")]
        fixture = self.write_fixture(thread_rows)
        cases, _ = plan([HISTORICAL, fixture])
        self.assertEqual(len(cases), 20)
        self.assertFalse(any(r["experiment"].endswith("threads") for r in cases))
        complete = self.write_fixture(self.synthetic_v2, "synthetic-complete.csv")
        self.assertEqual(plan([HISTORICAL, complete])[0], [])

    def test_inclusive_quartiles_compatibility(self):
        self.assertEqual(inclusive_quartiles([0, 10, 20, 30]), [7.5, 15.0, 22.5])
        try:
            from statistics import quantiles
        except ImportError:
            return  # Python 3.6/3.7 have no standard implementation to compare.
        for count in range(2, 35):
            values = [float(r["runtime_s"]) for r in self.rows[:count]]
            self.assertEqual(inclusive_quartiles(values), quantiles(values, n=4, method="inclusive"))

    def test_merge_without_site_packages_or_statistics_quantiles(self):
        fixture = self.write_fixture(self.synthetic_v2)
        combined = self.folder / "stdlib-only.csv"
        # Hide site-packages (including Matplotlib) and the newer statistics
        # API, then exercise the real merge CLI with synthetic temporary data.
        code = '''import runpy, statistics, sys
if hasattr(statistics, "quantiles"):
    del statistics.quantiles
sys.path.insert(0, sys.argv[1])
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''
        subprocess.run([sys.executable, "-B", "-S", "-c", code, str(TOOLS),
                        str(TOOLS / "merge_samples.py"), str(HISTORICAL), str(fixture),
                        "--out", str(combined)], check=True, capture_output=True, text=True)
        self.assertEqual(len(read_samples([combined])[0]), 1026)

    def test_resume_after_first_configuration(self):
        first = [r for r in self.synthetic_v2 if r["experiment"] == "size" and r["nx"] == "128"]
        self.assertEqual(len(first), 9)
        fixture = self.write_fixture(first)
        cases, _ = plan([HISTORICAL, fixture])
        self.assertEqual(len(cases), 35)
        self.assertFalse(any(r["experiment"] == "size" and r["nx"] == "128" for r in cases))

    @unittest.skipUnless(os.environ.get("BENCHMARK_TEST_BASH"), "Set BENCHMARK_TEST_BASH to test the Bash launcher")
    def test_launcher_cannot_consume_remaining_cases(self):
        cases, _ = plan([HISTORICAL])
        cases = cases[:3]
        with (self.folder / "cases.tsv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(cases[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(cases)
        source = (TOOLS / "extend_v2.slurm").read_text()
        # Exercise the actual batch loop and shared launcher, with an srun stub
        # that greedily consumes stdin. Never invoke Julia, Slurm or MPI.
        loop = source[source.index("planned=$(("):source.index('echo "New samples')]
        script = self.folder / "check-launcher.sh"
        script.write_bytes(('''set -euo pipefail
source "$1"
out="$2"
uenv=unused view=unused SLURM_JOB_NUM_NODES=1 SLURM_CPUS_ON_NODE=288
launched=0
srun() {
    [[ " $* " == *" --input=none "* ]]
    cat > /dev/null
    launched=$((launched + 1))
}
''' + loop + '\n[[ "$launched" == 3 ]]\n').encode())
        result = subprocess.run([os.environ["BENCHMARK_TEST_BASH"], script.as_posix(),
                                 (TOOLS / "run_case.sh").as_posix(), self.folder.as_posix()],
                                check=True, capture_output=True, text=True, timeout=20,
                                stdin=subprocess.DEVNULL)
        self.assertIn("Completed 3/3 configurations", result.stdout)

    def test_duplicates_incomplete_and_changed_protocol_fail(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_samples([HISTORICAL, HISTORICAL])
        incomplete = self.write_fixture(self.synthetic_v2[:-1])
        with self.assertRaisesRegex(ValueError, "Missing"):
            read_samples([HISTORICAL, incomplete])
        changed = self.write_fixture([{**r, "steps": "201"} for r in self.synthetic_v2], "changed.csv")
        with self.assertRaisesRegex(ValueError, "Mixed"):
            read_samples([HISTORICAL, changed])

    def test_incompatible_problem_and_hardware_fail(self):
        changed = self.write_fixture([{**r, "physical_time": "999"} for r in self.synthetic_v2])
        with self.assertRaisesRegex(ValueError, "physical times"):
            read_samples([HISTORICAL, changed])
        normal = self.write_fixture(self.synthetic_v2)
        (self.folder / "hardware.txt").write_text("Architecture: x86_64\nModel name: different CPU\n")
        with self.assertRaisesRegex(ValueError, "hardware"):
            read_samples([HISTORICAL, normal])

    def test_incomplete_v2_curve_fails(self):
        # Complete sample groups, but an entire configuration is absent.
        missing = tuple(self.synthetic_v2[-1][k] for k in CONFIG)
        fixture = self.write_fixture([r for r in self.synthetic_v2 if tuple(r[k] for k in CONFIG) != missing])
        summary = load([HISTORICAL, fixture])
        with self.assertRaisesRegex(ValueError, "configurations"):
            curves_for(summary, missing[0])

    def test_merge_plot_and_no_overwrite(self):
        fixture = self.write_fixture(self.synthetic_v2)
        combined = self.folder / "combined" / "samples.csv"
        merge = [sys.executable, "-B", str(TOOLS / "merge_samples.py"), str(HISTORICAL), str(fixture), "--out", str(combined)]
        subprocess.run(merge, check=True, capture_output=True, text=True)
        rows, _ = read_samples([combined])
        self.assertEqual(len(rows), 1026)
        self.assertEqual(rows[:len(self.rows)], self.rows)
        provenance = json.loads(Path(str(combined) + ".provenance.json").read_text())
        self.assertEqual(provenance["sources"][0]["sha256"], self.original_hash)
        self.assertNotEqual(subprocess.run(merge, capture_output=True).returncode, 0)
        plots = self.folder / "new-plots"
        plot = [sys.executable, "-B", str(TOOLS / "plot.py"), str(combined), "--out", str(plots)]
        subprocess.run(plot, check=True, capture_output=True, text=True)
        for experiment in EXPERIMENTS:
            self.assertTrue((plots / f"{experiment}.png").is_file())
            self.assertTrue((plots / f"{experiment}.pdf").is_file())
        self.assertTrue((plots / "summary.csv").is_file())
        self.assertNotEqual(subprocess.run(plot, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
