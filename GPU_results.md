> USE_MPI=false HIDE_COMMUNICATION=false \
> srun -N1 -n1 --ntasks-per-node=1 --gpus-per-task=1 \
>     julia --project -t 1 tests/runtests.jl
Test Summary:                                |  Pass  Total  Time
Serial equivalence, halos and physical walls | 52951  52951  6.1s
Maximum field difference from original serial solver: 5.022e-16

> USE_MPI=true HIDE_COMMUNICATION=false \
> srun -N1 -n1 --ntasks-per-node=1 --gpus-per-task=1 \
>     julia --project -t 1 tests/runtests.jl
Global grid: 31x38x1 (nprocs: 1, dims: 1x1x1; device support: CUDA-aware)
Test Summary:                                |  Pass  Total   Time
Serial equivalence, halos and physical walls | 49759  49759  14.1s
Maximum field difference from original serial solver: 5.022e-16

> USE_MPI=true HIDE_COMMUNICATION=false \
> srun -N1 -n4 --ntasks-per-node=4 --gpus-per-task=1 \
>     julia --project -t 1 tests/runtests.jl
Global grid: 31x38x1 (nprocs: 4, dims: 1x4x1; device support: CUDA-aware)
Test Summary:                                |  Pass  Total   Time
Serial equivalence, halos and physical walls | 14815  14815  12.0s
Test Summary:                                |  Pass  Total   Time
Serial equivalence, halos and physical walls | 16112  16112  11.9s
Test Summary:                                |  Pass  Total   Time
Serial equivalence, halos and physical walls | 14768  14768  11.9s
Test Summary:                                |  Pass  Total   Time
Serial equivalence, halos and physical walls | 16112  16112  11.9s
Maximum field difference from original serial solver: 5.022e-16

> USE_MPI=true HIDE_COMMUNICATION=true \
> srun -N1 -n4 --ntasks-per-node=4 --gpus-per-task=1 \
> julia --project -t 1 tests/runtests.jl
Global grid: 31x38x1 (nprocs: 4, dims: 1x4x1; device support: CUDA-aware)
Test Summary:                                |  Pass  Total   Time
Serial equivalence, halos and physical walls | 14768  14768  12.3s
Test Summary:                                |  Pass  Total   Time
Test Summary:                                |  Pass  Total   Time
Serial equivalence, halos and physical walls | 16112  16112  12.3s
Serial equivalence, halos and physical walls | 14815  14815  12.6s
Test Summary:                                |  Pass  Total   Time
Serial equivalence, halos and physical walls | 16112  16112  12.3s
Maximum field difference from original serial solver: 5.022e-16

