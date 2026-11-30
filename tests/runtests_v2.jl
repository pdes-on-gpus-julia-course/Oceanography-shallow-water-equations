# Optional historical xPU_v2; selected explicitly, never part of default campaigns.
# Shared flags: --solver NAME, --mpi/--no-mpi, --stoker-full, --nx/--ny/--steps.
# Use --help for all options. One solver/backend per Julia process.
const DEFAULT_TEST_SOLVER = "v2"
include(joinpath(@__DIR__, "support", "runner.jl"))
