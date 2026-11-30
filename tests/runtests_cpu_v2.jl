# CPU_v2 direct MPI; CPU threads, uneven blocks and shared physical checks.
# Shared flags: --solver NAME, --mpi/--no-mpi, --stoker-full, --nx/--ny/--steps.
# Use --help for all options. One solver/backend per Julia process.
const DEFAULT_TEST_SOLVER = "cpu_v2"
include(joinpath(@__DIR__, "support", "runner.jl"))
