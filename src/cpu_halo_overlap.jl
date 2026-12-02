# CPU overlap. Each face owns its buffers until Waitall, including eager sends.
# Finish y before packing x so that diagonal halo values propagate.
function cpu_halo_plan(h, comm, fields)
    faces = map((2, 1)) do dim
        neighbors = MPI.Cart_shift(comm, dim - 1, 1)
        [(; A, dim, peer=neighbors[side], side,
            width=2 + size(A, dim) - size(h, dim),
            tag=2 * field, send=Vector{eltype(A)}(undef, size(A, 3-dim)),
            recv=Vector{eltype(A)}(undef, size(A, 3-dim)))
         for (field, A) in enumerate(fields) for side in 1:2 if neighbors[side] != MPI.PROC_NULL]
    end
    return filter(!isempty, faces)
end

function cpu_overlap!(compute!, ranges, bw, stages, comm)
    splitter = ParallelStencil.ParallelKernel
    for border in splitter.get_ranges_outer(bw, ranges)
        compute!(border)
    end
    xr, yr, zr = only(splitter.get_ranges_inner(bw, ranges))
    for (stage, faces) in enumerate(stages)
        reqs = MPI.Request[]
        for f in faces
            n = size(f.A, f.dim)
            index = f.side == 1 ? f.width : n - f.width + 1
            copyto!(f.send, selectdim(f.A, f.dim, index))
            push!(reqs, MPI.Irecv!(f.recv, comm; source=f.peer, tag=f.tag + 2-f.side))
            push!(reqs, MPI.Isend(f.send, comm; dest=f.peer, tag=f.tag + f.side-1))
        end
        # Divide independent interior rows among active exchange directions.
        # Poll between tiles even on MPI implementations without a progress thread.
        lo = first(yr) + div((stage-1) * length(yr), length(stages))
        hi = first(yr) + div(stage * length(yr), length(stages)) - 1
        pending = true
        for j in lo:128:hi
            compute!((xr, j:min(j+127, hi), zr))
            pending && (pending = !MPI.Testall(reqs))
        end
        MPI.Waitall(reqs)
        for f in faces
            index = f.side == 1 ? 1 : size(f.A, f.dim)
            copyto!(selectdim(f.A, f.dim, index), f.recv)
        end
    end
    return nothing
end
