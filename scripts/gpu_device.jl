# Shared by tests and benchmarks; include only for a real CUDA run.
module GPUDeviceSelection
using CUDA
using MPI

"""Select a device before solver allocation. Return whether we initialized MPI."""
function select_device!(use_mpi)
    CUDA.functional() || error("A functional CUDA device is required")
    owns_mpi = use_mpi && !MPI.Initialized()
    owns_mpi && MPI.Init()
    local_rank = 0
    if use_mpi
        local_comm = MPI.Comm_split_type(MPI.COMM_WORLD, MPI.COMM_TYPE_SHARED,
                                         MPI.Comm_rank(MPI.COMM_WORLD))
        try
            local_rank = MPI.Comm_rank(local_comm)
        finally
            MPI.free(local_comm)
        end
    end
    count = length(CUDA.devices())
    # Slurm --gpus-per-task=1 masks devices separately for each rank.
    device = count == 1 ? 0 : local_rank
    device < count || error("Not enough visible GPUs for local rank $local_rank")
    CUDA.device!(device)
    println("CUDA placement: local_rank=$local_rank device=$(CUDA.device()) visible=$count")
    return owns_mpi
end
end
