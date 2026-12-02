# xPU y-slabs; --cpu/--gpu, MPI and optional communication hiding.
# Shared flags: --solver NAME, --mpi/--no-mpi, --stoker-full, --nx/--ny/--steps.
# Use --help for all options. One solver/backend per Julia process.
const DEFAULT_TEST_SOLVER = "base"
include(joinpath(@__DIR__, "support", "runner.jl"))
