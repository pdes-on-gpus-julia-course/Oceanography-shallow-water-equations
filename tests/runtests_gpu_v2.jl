# GPU_v2 CUDA by default; CUDA-aware MPI with optional hiding. --cpu checks kernels only.
# Shared flags: --solver NAME, --mpi/--no-mpi, --stoker-full, --nx/--ny/--steps.
# Use --help for all options. One solver/backend per Julia process.
const DEFAULT_TEST_SOLVER = "gpu_v2"
include(joinpath(@__DIR__, "support", "runner.jl"))
