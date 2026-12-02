# GPU-only v2: queue timestep kernels asynchronously on the current task's stream.
# MPI topology and synchronous halo exchanges use MPI.jl directly.
# Multi-rank GPU exchanges require a CUDA-aware MPI implementation.

module ShallowWater2D_GPU_MPI

using CUDA

using ParallelStencil
@init_parallel_stencil(CUDA, Float64, 2, inbounds=true)
CUDA.allowscalar(false)

using MPI

export initialize_state, compute_timestep, step!, synchronize_backend,
       initialize_halos!, gather_state, volume, minimum_depth, finalize_grid

function initialize_state(p; use_mpi=false, hide_communication=false, boundary_width=(2, 2))
    hide_communication && !use_mpi && error("Communication hiding requires MPI")

    p.nx >= 3 && p.ny >= 3 || error("At least three cells per direction are required")
    nx, ny = p.nx, p.ny

    # Global resolution
    dx, dy = p.lx / p.nx, p.ly / p.ny
    _dx, _dy = 1 / dx, 1 / dy

    # Global grid
    xc_global = LinRange(-p.lx / 2 + dx / 2 , p.lx / 2 - dx / 2, p.nx)
    yc_global= LinRange(-p.ly / 2 + dy / 2, p.ly / 2 - dy / 2, p.ny)

    if use_mpi
        # p.nx, p.ny always describe the GLOBAL physical problem.

        MPI.Initialized() || MPI.Init()
        nprocs = MPI.Comm_size(MPI.COMM_WORLD)
        Px, Py = MPI.Dims_create(nprocs, (0, 0))

        if p.nx ÷ Px < 3
            error("Too many processes along x")
        end

        if p.ny ÷ Py < 3
            error("Too many processes along y")
        end

        comm = MPI.Cart_create(MPI.COMM_WORLD, (Px, Py); periodic=(false, false), reorder=false)
        rank = MPI.Comm_rank(comm)
        cx, cy = MPI.Cart_coords(comm)

        # Cart_shift uses zero-based dimension numbers: x=0, y=1.
        neighbors = (MPI.Cart_shift(comm, 0, 1), MPI.Cart_shift(comm, 1, 1))

        # Find number of cells per process and remainder along each direction.
        qx = p.nx ÷ Px
        qy = p.ny ÷ Py
        rx = p.nx % Px
        ry = p.ny % Py

        # First rx processes along x get an extra column.
        if cx < rx
            nx_owned = qx + 1
        else
            nx_owned = qx
        end

        # First ry processes along y get an extra row.
        if cy < ry
            ny_owned = qy + 1
        else
            ny_owned = qy
        end

        # Number of cells before this block in the global grid.
        offset_x = cx * qx + min(cx, rx)
        offset_y = cy * qy + min(cy, ry)

        # Dimension of local array
        nx = nx_owned + 2
        ny = ny_owned + 2

        # Indexing that define our local domain excluding ghost cells.
        ilo, ihi = 2, nx - 1
        jlo, jhi = 2, ny - 1

        left = cx == 0 # left = 1 if cx == 0
        right = cx == Px - 1 # right = 1 if cx == Px - 1

        bottom = cy == 0 # bottom = 1 if cy == 0
        top = cy == Py - 1 # top = 1 if cy == Py - 1

        # Coordinates include both internal and exterior halo cells.
        xc = zeros(nx)
        for i in 1:nx
            ig = offset_x + i - 1 # global index

            if 1 <= ig <= p.nx # if inside physical domain, use global grid points
                xc[i] = xc_global[ig]
            else # if halo is outside physical domain, use ghost points
                xc[i] = -p.lx/2 + (ig - 0.5) * dx
            end
        end

        yc = zeros(ny)
        for i in 1:ny
            ig = offset_y + i - 1

            if 1 <= ig <= p.ny
                yc[i] = yc_global[ig]
            else
                yc[i] = -p.ly/2 + (ig - 0.5) * dy
            end
        end
    else
        rank, nprocs = 0, 1
        comm = nothing
        neighbors = nothing
        offset_x, offset_y = 0, 0

        ilo, ihi = 1, nx
        jlo, jhi = 1, ny

        left, right = true, true
        bottom, top = true, true

        xc, yc = xc_global, yc_global

    end


    if hide_communication
        nprocs > 1 || error("Communication hiding needs at least two MPI ranks")
        bx, by = boundary_width
        fits = bx >= 2 && by >= 2 && nx-1 > 2bx && ny-1 > 2by
        MPI.Allreduce(fits, MPI.LAND, comm) || error("Invalid hiding boundary widths for local grid")
    end

    h = @zeros(nx, ny)
    B = @zeros(nx, ny)
    ζ = @zeros(nx, ny)
    Vx = @zeros(nx + 1, ny)
    Vy = @zeros(nx, ny + 1)
    qx = @zeros(nx + 1, ny)
    qy = @zeros(nx, ny + 1)
    qxc = @zeros(nx, ny)
    qyc = @zeros(nx, ny)
    qxv = @zeros(nx + 1, ny - 1)
    qyv = @zeros(nx - 1, ny + 1)
    dVxx = @zeros(nx, ny)
    dVxy = @zeros(nx - 1, ny + 1)
    dVyx = @zeros(nx + 1, ny - 1)
    dVyy = @zeros(nx, ny)


    state = (; h, B, ζ, Vx, Vy, qx, qy, qxc, qyc, qxv, qyv,
              dVxx, dVxy, dVyx, dVyy)
    halo_buffers = use_mpi ? (; (name => allocate_halo_buffers(getproperty(state, name))
                                for name in (:h, :Vx, :Vy, :qx, :qy))...) : nothing

    grid = (; halo_buffers, neighbors,
              dx, _dx, dy, _dy, xc, yc, use_mpi, me=rank, nprocs, comm,
             offset_x, offset_y, ilo, ihi, jlo, jhi, left, right, bottom, top,
             hide_communication, boundary_width)

    return state, grid
end

function synchronize_backend()
    CUDA.synchronize()
    return nothing
end

@views function compute_timestep(state, p, grid, t)

    ir = grid.ilo:grid.ihi  # physical x coordinates (exludes halo)
    jr = grid.jlo:grid.jhi  # physical y coordinates (exludes halo)

    maxima = [ maximum(state.h[ir, jr]),                         # maximum profoundness in physical domain
               maximum(abs, state.Vx[grid.ilo:grid.ihi+1, jr]),  # maximum x-velocity in physical domain
               maximum(abs, state.Vy[ir, grid.jlo:grid.jhi+1]) ] # maximum y-velocity in physical domain

    if grid.nprocs > 1
        MPI.Allreduce!(maxima, MPI.MAX, grid.comm)
    end

    c = sqrt(p.g * maxima[1])
    Δt = p.cfl / ((maxima[2] + c) / grid.dx + (maxima[3] + c) / grid.dy)

    return min(Δt, p.ttot - t)
end

# All reads here precede the in-place velocity updates, just as in the serial code.
@parallel_indices (ix, iy) function compute_averages!(
    qx, qy, Vx, Vy,
    qxc, qyc, qxv, qyv, dVxx, dVxy, dVyx, dVyy,
    nx, ny, ilo, ihi, jlo, jhi, left, right, bottom, top)

    # update fluxes and velocity differences on cell-centered grids.
    if ix <= nx && iy <= ny
        qxc[ix, iy] = 0.5 * (qx[ix, iy] + qx[ix+1, iy])
        qyc[ix, iy] = 0.5 * (qy[ix, iy] + qy[ix, iy+1])
        dVxx[ix, iy] = Vx[ix+1, iy] - Vx[ix, iy]
        dVyy[ix, iy] = Vy[ix, iy+1] - Vy[ix, iy]
    end

    # update fluxes and velocity differences on staggered grids.
    if ix <= nx + 1 && iy <= ny - 1
        qxv[ix, iy] = 0.5 * (qx[ix, iy] + qx[ix, iy+1])

        if 2 <= ix <= nx
            if (left && ix == ilo) || (right && ix == ihi + 1)
                dVyx[ix, iy] = 0.0
            else
                dVyx[ix, iy] = Vy[ix, iy+1] - Vy[ix-1, iy+1]
            end
        end
    end

    if ix <= nx - 1 && iy <= ny + 1
        qyv[ix, iy] = 0.5 * (qy[ix, iy] + qy[ix+1, iy])
        if 2 <= iy <= ny
            # Zero tangential differences at PHYSICAL walls only.
            if (bottom && iy == jlo) || (top && iy == jhi + 1)
                dVxy[ix, iy] = 0.0
            else
                dVxy[ix, iy] = Vx[ix+1, iy] - Vx[ix+1, iy-1]
            end
        end
    end
    return nothing
end

@parallel_indices (ix, iy) function update_velocities!(Vx, Vy, ζ, h, qxc, qyc, qxv, qyv,
        dVxx, dVxy, dVyx, dVyy, Δt, g, dx, dy, _dx, _dy, nx, ny,
        ilo, ihi, jlo, jhi, left, right, bottom, top)
    if 2 <= ix <= nx && ilo <= ix <= ihi + 1 && jlo <= iy <= jhi
        if (left && ix == ilo) || (right && ix == ihi + 1)
            Vx[ix, iy] = 0.0
        else
            i = ix - 1
            face_depth = 0.5 * (h[i, iy] + h[i+1, iy])
            Vx[ix, iy] -= Δt * (
                (max(qxc[i, iy], 0) * dVxx[i, iy] +
                 min(qxc[i+1, iy], 0) * dVxx[i+1, iy]) / (face_depth * dx) +
                (max(qyv[i, iy], 0) * dVxy[i, iy] +
                 min(qyv[i, iy+1], 0) * dVxy[i, iy+1]) / (face_depth * dy) +
                g * (ζ[i+1, iy] - ζ[i, iy]) * _dx)
        end
    end
    if ilo <= ix <= ihi && 2 <= iy <= ny && jlo <= iy <= jhi + 1
        if (bottom && iy == jlo) || (top && iy == jhi + 1)
            Vy[ix, iy] = 0.0
        else
            j = iy - 1
            face_depth = 0.5 * (h[ix, j] + h[ix, j+1])
            Vy[ix, iy] -= Δt * (
                (max(qxv[ix, j], 0) * dVyx[ix, j] +
                 min(qxv[ix+1, j], 0) * dVyx[ix+1, j]) / (face_depth * dx) +
                (max(qyc[ix, j], 0) * dVyy[ix, j] +
                 min(qyc[ix, j+1], 0) * dVyy[ix, j+1]) / (face_depth * dy) +
                g * (ζ[ix, j+1] - ζ[ix, j]) * _dy)
        end
    end
    return nothing
end

@parallel_indices (ix, iy) function update_q!(qx, qy, Vx, Vy, h,
        nx, ny, ilo, ihi, jlo, jhi, left, right, bottom, top)

    # Shift the launch index by one to address the interior x faces.
    i = ix + 1
    if 2 <= i <= nx && ilo <= i <= ihi + 1 && jlo <= iy <= jhi
        if (left && i == ilo) || (right && i == ihi + 1)
            qx[i, iy] = 0.0
        else
            qx[i, iy] = max(Vx[i, iy], 0) * h[i-1, iy] +
                        min(Vx[i, iy], 0) * h[i, iy]
        end
    end
    # The y faces use the same shift in the second direction.
    j = iy + 1
    if ilo <= ix <= ihi && 2 <= j <= ny && jlo <= j <= jhi + 1
        if (bottom && j == jlo) || (top && j == jhi + 1)
            qy[ix, j] = 0.0
        else
            qy[ix, j] = max(Vy[ix, j], 0) * h[ix, j-1] +
                        min(Vy[ix, j], 0) * h[ix, j]
        end
    end
    return nothing
end

@parallel_indices (ix, iy) function update_h!(h, qx, qy, Δt, _dx, _dy, ilo, ihi, jlo, jhi)

    if ilo <= ix <= ihi && jlo <= iy <= jhi
        h[ix, iy] -= Δt * ((qx[ix+1, iy] - qx[ix, iy]) * _dx +
                           (qy[ix, iy+1] - qy[ix, iy]) * _dy)
    end
    return nothing
end

@parallel_indices (ix, iy) function update_surface!(ζ, h, B)
    ζ[ix, iy] = h[ix, iy] + B[ix, iy]
    return nothing
end

# Reuse contiguous GPU buffers for the strided x strips and contiguous y strips.
function allocate_halo_buffers(A)
    return ntuple(2) do dim
        n = size(A, 3 - dim)
        (; send=similar(A, n), recv=similar(A, n))
    end
end

@parallel_indices i function pack_halo!(buffer, A, dim, index)
    if dim == 1
        buffer[i] = A[index, i]
    else
        buffer[i] = A[i, index]
    end
    return nothing
end

@parallel_indices i function unpack_halo!(A, buffer, dim, index)
    if dim == 1
        A[index, i] = buffer[i]
    else
        A[i, index] = buffer[i]
    end
    return nothing
end

function exchange_halos!(state, grid, fields)
    grid.use_mpi || return nothing
    # Full y strips are exchanged first; the x exchange then propagates corners.
    for dim in (2, 1)
        low, high = grid.neighbors[dim]
        low == MPI.PROC_NULL && high == MPI.PROC_NULL && continue
        for name in fields
            A = getproperty(state, name)
            send, recv = getproperty(grid.halo_buffers, name)[dim]
            n = size(A, dim)
            # Normal-face fields have one extra shared face: overlap 3 vs 2.
            overlap = 2 + n - size(state.h, dim)
            ranges = (1:length(send),)
            # @parallel completes packing before MPI accesses the device buffer.
            if low != MPI.PROC_NULL
                @parallel ranges pack_halo!(send, A, dim, overlap)
            end
            MPI.Sendrecv!(send, recv, grid.comm;
                          dest=low, source=high, sendtag=2dim, recvtag=2dim)
            if high != MPI.PROC_NULL
                @parallel ranges unpack_halo!(A, recv, dim, n)
            end

            if high != MPI.PROC_NULL
                @parallel ranges pack_halo!(send, A, dim, n - overlap + 1)
            end
            MPI.Sendrecv!(send, recv, grid.comm;
                          dest=high, source=low, sendtag=2dim+1, recvtag=2dim+1)
            if low != MPI.PROC_NULL
                @parallel ranges unpack_halo!(A, recv, dim, 1)
            end
        end
    end
    return nothing
end

function initialize_halos!(state, grid)
    synchronize_backend()
    if grid.use_mpi
        exchange_halos!(state, grid, (:h, :Vx, :Vy, :qx, :qy))
        @parallel (1:size(state.h, 1), 1:size(state.h, 2)) update_surface!(state.ζ, state.h, state.B)
    end
    return nothing
end

flux_ranges(state) = (1:(size(state.h, 1)-1), 1:(size(state.h, 2)-1), 1:1)

function launch_fluxes!(qx, qy, state, grid, ranges)
    nx, ny = size(state.h)
    @parallel ranges update_q!(qx, qy, state.Vx, state.Vy, state.h,
        nx, ny, grid.ilo, grid.ihi, grid.jlo, grid.jhi, grid.left, grid.right, grid.bottom, grid.top)
end

function step!(state, p, grid, Δt)
    
    (; h, B, ζ, Vx, Vy, qx, qy, qxc, qyc, qxv, qyv,
       dVxx, dVxy, dVyx, dVyy) = state
    dx, _dx, dy, _dy = grid.dx, grid._dx, grid.dy, grid._dy
    nx, ny = size(h)
    ilo, ihi, jlo, jhi = grid.ilo, grid.ihi, grid.jlo, grid.jhi
    left, right, bottom, top = grid.left, grid.right, grid.bottom, grid.top

    # All launches below use the current task's CUDA stream. Stream ordering
    # preserves dependencies without making the CPU wait after each kernel.
    @parallel_async (1:nx+1, 1:ny+1) compute_averages!(
        qx, qy, Vx, Vy,
        qxc, qyc, qxv, qyv, dVxx, dVxy, dVyx, dVyy,
        nx, ny, ilo, ihi, jlo, jhi, left, right, bottom, top)
    @parallel_async (1:nx, 1:ny) update_velocities!(Vx, Vy, ζ, h, qxc, qyc, qxv, qyv,
        dVxx, dVxy, dVyx, dVyy, Δt, p.g, dx, dy, _dx, _dy, nx, ny,
        ilo, ihi, jlo, jhi, left, right, bottom, top)

    if grid.hide_communication
        ranges_q = flux_ranges(state)
        bw = grid.boundary_width
        @hide_communication bw begin
            @parallel ranges_q update_q!(qx, qy, Vx, Vy, h,
                nx, ny, ilo, ihi, jlo, jhi, left, right, bottom, top)
            exchange_halos!(state, grid, (:qx, :qy, :Vx, :Vy))
        end
        @hide_communication bw begin
            @parallel (1:nx, 1:ny, 1:1) update_h!(h, qx, qy, Δt, _dx, _dy, ilo, ihi, jlo, jhi)
            exchange_halos!(state, grid, (:h,))
        end
    else
        @parallel_async (1:nx, 1:ny) update_q!(qx, qy, Vx, Vy, h,
            nx, ny, ilo, ihi, jlo, jhi, left, right, bottom, top)
        # The synchronous packing kernels finish prior stream work before MPI reads it.
        exchange_halos!(state, grid, (:qx, :qy, :Vx, :Vy))
        @parallel_async (1:nx, 1:ny) update_h!(h, qx, qy, Δt, _dx, _dy, ilo, ihi, jlo, jhi)
        exchange_halos!(state, grid, (:h,))
    end
    @parallel_async (1:nx, 1:ny) update_surface!(ζ, h, B)
    # Keep step! complete on return, including without MPI or without neighbors.
    synchronize_backend()
    return nothing
end

@views function volume(state, grid)
    v = sum(state.h[grid.ilo:grid.ihi, grid.jlo:grid.jhi]) * grid.dx * grid.dy
    return grid.use_mpi ? MPI.Allreduce(v, MPI.SUM, grid.comm) : v
end

@views function minimum_depth(state, grid)
    v = minimum(state.h[grid.ilo:grid.ihi, grid.jlo:grid.jhi])
    return grid.use_mpi ? MPI.Allreduce(v, MPI.MIN, grid.comm) : v
end

# Gather only when plotting/saving/testing. All ranks call; only rank 0 returns data.
@views function gather_state(state, p, grid; fields=(:h, :B, :ζ, :Vx, :Vy, :qx, :qy))
    if !grid.use_mpi
        return (; (name => Array(getproperty(state, name)) for name in fields)...)
    end
    values = map(fields) do name
        A = getproperty(state, name)
        xface, yface = name in (:Vx, :qx), name in (:Vy, :qy)
        # Own lower faces at MPI interfaces; only exterior ranks append the
        # final physical wall face. No duplicate interface faces or halo cells.
        iend = grid.ihi + (xface && grid.right)
        jend = grid.jhi + (yface && grid.top)
        local_A = Array(A[grid.ilo:iend, grid.jlo:jend])
        metadata = reshape(MPI.Allgather(
            [grid.offset_x, grid.offset_y, size(local_A, 1), size(local_A, 2)],
            grid.comm), 4, grid.nprocs)
        counts = vec(metadata[3, :] .* metadata[4, :])
        packed = grid.me == 0 ? Vector{eltype(local_A)}(undef, sum(counts)) : nothing
        recvbuf = grid.me == 0 ? MPI.VBuffer(packed, counts) : nothing
        MPI.Gatherv!(vec(local_A), recvbuf, grid.comm; root=0)
        global_A = grid.me == 0 ? zeros(eltype(local_A), p.nx + xface, p.ny + yface) : nothing
        if grid.me == 0
            start = 1
            for r in 1:grid.nprocs
                ox, oy, ni, nj = metadata[:, r]
                block = reshape(view(packed, start:start + counts[r] - 1), ni, nj)
                global_A[ox+1:ox+ni, oy+1:oy+nj] .= block
                start += counts[r]
            end
        end
        global_A
    end
    return grid.me == 0 ? NamedTuple{fields}(values) : nothing
end

function finalize_grid(grid; finalize_mpi=true)
    if grid.use_mpi && !MPI.Finalized()
        MPI.free(grid.comm)
        finalize_mpi && MPI.Finalize()
    end
    return nothing
end

end # module
