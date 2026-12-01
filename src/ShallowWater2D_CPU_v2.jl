# V2:
# CPU CFL: threaded, column-wise SIMD scans with reusable host buffers.
# CPU point kernels: threaded columns and SIMD over contiguous x indices.
# h-face averages are evaluated on demand; velocity/flux and depth/surface
# updates are fused.
# Cartesian topology and staggered halo exchanges use MPI.jl directly.
# Include one solver version per Julia process, as with base and v1.

module ShallowWater2D_CPU_MPI

using ParallelStencil

@init_parallel_stencil(Threads, Float64, 2, inbounds=false) 

using MPI

include("cpu_halo_overlap.jl")

export initialize_state, compute_timestep, step!, synchronize_backend,
       initialize_halos!, gather_state, volume, minimum_depth, finalize_grid

function initialize_state(p; use_mpi=false, hide_communication=false, boundary_width=(2, 2))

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
        hide_communication && nprocs == 1 && error("Communication hiding needs at least two MPI ranks")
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

        if hide_communication
            error("Communication hiding requires use_mpi=true")
        end
    end
    

    if hide_communication
        if !(boundary_width isa Tuple{Int,Int})
            error("boundary_width must be a tuple of two integers, e.g. (2, 2)")
        end
        bx, by = boundary_width
        if bx < 2 || by < 2
            error("Boundary widths must be at least (2, 2) to prepare the halo send values")
        end

        # q launches on 1:nx-1, 1:ny-1; h launches on 1:nx, 1:ny.
        # Validate the smaller launch region so both retain a nonempty interior.
        # All ranks must reject an oversized width together, including uneven blocks.
        interior_exists = bx <= (nx - 2) ÷ 2 && by <= (ny - 2) ÷ 2
        if !MPI.Allreduce(interior_exists, MPI.LAND, comm)
            error("Boundary widths $boundary_width leave no interior on at least one MPI process; use smaller widths or disable hide_communication")
        end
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
    # Host scratch belongs to grid so state remains a collection of backend fields.
    # Each task owns a padded column (no threadid-based indexing).
    cfl_chunks = min(Threads.nthreads(), jhi - jlo + 2)
    cfl_partials = zeros(Float64, 8, cfl_chunks)
    cfl_maxima = zeros(Float64, 3)
    cpu_plans = if hide_communication
        (cpu_halo_plan(h, comm, (qx, qy, Vx, Vy)), cpu_halo_plan(h, comm, (h,)))
    else
        nothing
    end
    grid = (; cpu_plans, cfl_partials, cfl_maxima, halo_buffers, neighbors,
              dx, _dx, dy, _dy, xc, yc, use_mpi, me=rank, nprocs, comm,
             offset_x, offset_y, ilo, ihi, jlo, jhi, left, right, bottom, top,
             hide_communication, boundary_width)

    return state, grid
end

# Each field needs one reusable contiguous send/receive pair per direction.
# Packing also handles x strips, which are strided in Julia's column-major arrays.
function allocate_halo_buffers(A)
    return ntuple(2) do dim
        n = size(A, 3 - dim)
        (; send=Vector{eltype(A)}(undef, n), recv=Vector{eltype(A)}(undef, n))
    end
end

function exchange_halos!(state, grid, fields)
    grid.use_mpi || return nothing
    # Exchange y before x, including full strips. The second exchange propagates
    # the newly received y halos to diagonal neighbors, updating corners too.
    for dim in (2, 1)
        low, high = grid.neighbors[dim]
        low == MPI.PROC_NULL && high == MPI.PROC_NULL && continue
        for name in fields
            A = getproperty(state, name)
            send, recv = getproperty(grid.halo_buffers, name)[dim]
            n = size(A, dim)
            # Cell fields overlap by 2; normal-face fields by 3 (the interface
            # face is shared). Send index 2 or 3, respectively, to fill index 1
            # on the neighbor. Shared physical faces are never overwritten.
            overlap = 2 + size(A, dim) - size(state.h, dim)
            copyto!(send, selectdim(A, dim, overlap))
            MPI.Sendrecv!(send, recv, grid.comm;
                          dest=low, source=high, sendtag=2dim, recvtag=2dim)
            if high != MPI.PROC_NULL
                copyto!(selectdim(A, dim, n), recv)
            end

            copyto!(send, selectdim(A, dim, n - overlap + 1))
            MPI.Sendrecv!(send, recv, grid.comm;
                          dest=high, source=low, sendtag=2dim+1, recvtag=2dim+1)
            if low != MPI.PROC_NULL
                copyto!(selectdim(A, dim, 1), recv)
            end
        end
    end
    return nothing
end

function synchronize_backend()
    # Threaded CPU launches complete before returning.
    return nothing
end

# Iterate over parent arrays directly, avoiding Cartesian SubArray reductions.
# Chunk IDs, rather than thread IDs, make scratch ownership safe under migration.
function cpu_cfl_maxima!(state, grid)
    h, Vx, Vy = state.h, state.Vx, state.Vy
    ilo, ihi, jlo, jhi = grid.ilo, grid.ihi, grid.jlo, grid.jhi
    partials, maxima = grid.cfl_partials, grid.cfl_maxima
    chunks = size(partials, 2)
    rows = jhi - jlo + 1
    Threads.@threads for chunk in 1:chunks
        first_j = jlo + (chunk - 1) * rows ÷ chunks
        last_j = jlo + chunk * rows ÷ chunks - 1
        # An explicit local scope prevents the per-chunk accumulators from
        # capturing the final reduction's variables in the threaded closure.
        let hm = -Inf, xm = 0.0, ym = 0.0
            for j in first_j:last_j
                @inbounds @simd for i in ilo:ihi
                    hm = max(hm, h[i, j])
                end
                @inbounds @simd for i in ilo:ihi+1
                    xm = max(xm, abs(Vx[i, j]))
                end
            end
            # Vy has one more physical face row than the cell fields.
            first_y = jlo + (chunk - 1) * (rows + 1) ÷ chunks
            last_y = jlo + chunk * (rows + 1) ÷ chunks - 1
            for j in first_y:last_y
                @inbounds @simd for i in ilo:ihi
                    ym = max(ym, abs(Vy[i, j]))
                end
            end
            @inbounds begin
                partials[1, chunk] = hm
                partials[2, chunk] = xm
                partials[3, chunk] = ym
            end
        end
    end
    hm, xm, ym = -Inf, 0.0, 0.0
    @inbounds for chunk in 1:chunks
        hm = max(hm, partials[1, chunk])
        xm = max(xm, partials[2, chunk])
        ym = max(ym, partials[3, chunk])
    end
    maxima[1], maxima[2], maxima[3] = hm, xm, ym
    return maxima
end

@views function compute_timestep(state, p, grid, t)
    maxima = cpu_cfl_maxima!(state, grid)
    if grid.use_mpi
        MPI.Allreduce!(maxima, MPI.MAX, grid.comm)
    end
    c = sqrt(p.g * maxima[1])
    Δt = p.cfl / ((maxima[2] + c) / grid.dx + (maxima[3] + c) / grid.dy)
    return min(Δt, p.ttot - t)
end

# Expose contiguous x loops to SIMD on the CPU.
function cpu_points!(f::F, ranges, args::Vararg{Any,N}) where {F,N}
    Threads.@threads for j in ranges[2]
        @inbounds @simd for i in ranges[1]
            f(i, j, args...)
        end
    end
    return nothing
end

# Communication hiding uses direct @parallel calls so its range splitter sees
# the actual launches; the ordinary CPU path uses cpu_points! above.
macro launch_points(ranges, call)
    call isa Expr && call.head == :call || error("Expected a point-kernel call")
    point, args = call.args[1], call.args[2:end]
    return esc(:(cpu_points!($point, $ranges, $(args...))))
end

@inline function cell_averages!(i, j, qx, qy, Vx, Vy, qxc, qyc, dVxx, dVyy)
    @inbounds begin
        qxc[i, j] = 0.5 * (qx[i, j] + qx[i+1, j])
        qyc[i, j] = 0.5 * (qy[i, j] + qy[i, j+1])
        dVxx[i, j] = Vx[i+1, j] - Vx[i, j]
        dVyy[i, j] = Vy[i, j+1] - Vy[i, j]
    end
    return nothing
end

@parallel_indices (ix, iy) function cell_averages_kernel!(qx, qy, Vx, Vy, qxc, qyc, dVxx, dVyy)
    cell_averages!(ix, iy, qx, qy, Vx, Vy, qxc, qyc, dVxx, dVyy)
    return nothing
end

@inline function cross_x!(i, j, qx, Vy, qxv, dVyx)
    @inbounds begin
        qxv[i, j] = 0.5 * (qx[i, j] + qx[i, j+1])
        dVyx[i, j] = Vy[i, j+1] - Vy[i-1, j+1]
    end
    return nothing
end

@parallel_indices (ix, iy) function cross_x_kernel!(qx, Vy, qxv, dVyx)
    cross_x!(ix, iy, qx, Vy, qxv, dVyx)
    return nothing
end

@inline function cross_y!(i, j, qy, Vx, qyv, dVxy)
    @inbounds begin
        qyv[i, j] = 0.5 * (qy[i, j] + qy[i+1, j])
        dVxy[i, j] = Vx[i+1, j] - Vx[i+1, j-1]
    end
    return nothing
end

@parallel_indices (ix, iy) function cross_y_kernel!(qy, Vx, qyv, dVxy)
    cross_y!(ix, iy, qy, Vx, qyv, dVxy)
    return nothing
end

# Tangential gradients and discharge averages on physical wall faces are
# identically zero. Handle them separately from the branch-free interior.
@inline function zero_pair!(i, j, A, B)
    @inbounds begin
        A[i, j] = 0.0
        B[i, j] = 0.0
    end
    return nothing
end

@parallel_indices (ix, iy) function zero_pair_kernel!(A, B)
    zero_pair!(ix, iy, A, B)
    return nothing
end

@inline function velocity_flux_x!(ix, iy, Vx, qx, h, ζ, qxc, qyv, dVxx, dVxy,
                                  Δt, g, dx, dy, _dx)
    i = ix - 1
    @inbounds begin
        hx = 0.5 * (h[i, iy] + h[i+1, iy])
        v = Vx[ix, iy] - Δt * (
            (max(qxc[i, iy], 0) * dVxx[i, iy] +
             min(qxc[i+1, iy], 0) * dVxx[i+1, iy]) / (hx * dx) +
            (max(qyv[i, iy], 0) * dVxy[i, iy] +
             min(qyv[i, iy+1], 0) * dVxy[i, iy+1]) / (hx * dy) +
            g * (ζ[i+1, iy] - ζ[i, iy]) * _dx)
        Vx[ix, iy] = v
        qx[ix, iy] = max(v, 0) * h[i, iy] + min(v, 0) * h[ix, iy]
    end
    return nothing
end

@parallel_indices (ix, iy) function velocity_flux_x_kernel!(
        Vx, qx, h, ζ, qxc, qyv, dVxx, dVxy, Δt, g, dx, dy, _dx)
    velocity_flux_x!(ix, iy, Vx, qx, h, ζ, qxc, qyv, dVxx, dVxy, Δt, g, dx, dy, _dx)
    return nothing
end

@inline function velocity_flux_y!(ix, iy, Vy, qy, h, ζ, qxv, qyc, dVyx, dVyy,
                                  Δt, g, dx, dy, _dy)
    j = iy - 1
    @inbounds begin
        hy = 0.5 * (h[ix, j] + h[ix, j+1])
        v = Vy[ix, iy] - Δt * (
            (max(qxv[ix, j], 0) * dVyx[ix, j] +
             min(qxv[ix+1, j], 0) * dVyx[ix+1, j]) / (hy * dx) +
            (max(qyc[ix, j], 0) * dVyy[ix, j] +
             min(qyc[ix, j+1], 0) * dVyy[ix, j+1]) / (hy * dy) +
            g * (ζ[ix, j+1] - ζ[ix, j]) * _dy)
        Vy[ix, iy] = v
        qy[ix, iy] = max(v, 0) * h[ix, j] + min(v, 0) * h[ix, iy]
    end
    return nothing
end

@parallel_indices (ix, iy) function velocity_flux_y_kernel!(
        Vy, qy, h, ζ, qxv, qyc, dVyx, dVyy, Δt, g, dx, dy, _dy)
    velocity_flux_y!(ix, iy, Vy, qy, h, ζ, qxv, qyc, dVyx, dVyy, Δt, g, dx, dy, _dy)
    return nothing
end

# Map both normal faces by +1, as in v1's flux launch. This boundary-aware
# fallback lets the hiding splitter prepare ALL velocity and flux send rows.
# All old flux/velocity snapshots have completed before this kernel starts.
@parallel_indices (ix, iy) function velocity_flux_hidden!(
        Vx, Vy, qx, qy, h, ζ, qxc, qyc, qxv, qyv, dVxx, dVxy, dVyx, dVyy,
        Δt, g, dx, dy, _dx, _dy, ilo, ihi, jlo, jhi, left, right, bottom, top)
    i, j = ix + 1, iy + 1
    if ilo <= i <= ihi+1 && jlo <= iy <= jhi
        if (left && i == ilo) || (right && i == ihi+1)
            zero_pair!(i, iy, Vx, qx)
        else
            velocity_flux_x!(i, iy, Vx, qx, h, ζ, qxc, qyv, dVxx, dVxy,
                             Δt, g, dx, dy, _dx)
        end
    end
    if ilo <= ix <= ihi && jlo <= j <= jhi+1
        if (bottom && j == jlo) || (top && j == jhi+1)
            zero_pair!(ix, j, Vy, qy)
        else
            velocity_flux_y!(ix, j, Vy, qy, h, ζ, qxv, qyc, dVyx, dVyy,
                             Δt, g, dx, dy, _dy)
        end
    end
    return nothing
end

@parallel_indices (ix, iy) function update_q!(qx, qy, Vx, Vy, h,
        nx, ny, ilo, ihi, jlo, jhi, left, right, bottom, top)
    # Offset both normal-face indices by one. A width of two in launch indices
    # then covers send index 3 for normal faces and index 2 for cell fields.
    i = ix + 1
    if 2 <= i <= nx && ilo <= i <= ihi + 1 && jlo <= iy <= jhi
        if (left && i == ilo) || (right && i == ihi + 1)
            qx[i, iy] = 0.0
        else
            qx[i, iy] = max(Vx[i, iy], 0) * h[i-1, iy] +
                        min(Vx[i, iy], 0) * h[i, iy]
        end
    end
    # Offset normal faces by one: with launch rows 1:ny-1, a boundary width
    # of two contains BOTH overlap-2 cell send rows and overlap-3 face send rows.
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

@inline function depth_surface!(i, j, h, ζ, B, qx, qy, Δt, _dx, _dy)
    @inbounds begin
        depth = h[i, j] - Δt * ((qx[i+1, j] - qx[i, j]) * _dx +
                                (qy[i, j+1] - qy[i, j]) * _dy)
        h[i, j] = depth
        ζ[i, j] = depth + B[i, j]
    end
    return nothing
end

@parallel_indices (ix, iy) function depth_surface_kernel!(h, ζ, B, qx, qy, Δt, _dx, _dy)
    depth_surface!(ix, iy, h, ζ, B, qx, qy, Δt, _dx, _dy)
    return nothing
end

# Hiding requires the full padded launch so its boundary bands match the halo
# send indices. Ordinary launches below use only the physical interior.
@parallel_indices (ix, iy) function depth_surface_hidden!(
        h, ζ, B, qx, qy, Δt, _dx, _dy, ilo, ihi, jlo, jhi)
    if ilo <= ix <= ihi && jlo <= iy <= jhi
        depth_surface!(ix, iy, h, ζ, B, qx, qy, Δt, _dx, _dy)
    end
    return nothing
end

# Keep the singleton third range for the communication-hiding splitter.
flux_ranges(state) = (1:(size(state.h, 1)-1), 1:(size(state.h, 2)-1), 1:1)

function launch_fluxes!(qx, qy, state, grid, ranges)
    nx, ny = size(state.h)
    @parallel ranges update_q!(qx, qy, state.Vx, state.Vy, state.h,
        nx, ny, grid.ilo, grid.ihi, grid.jlo, grid.jhi,
        grid.left, grid.right, grid.bottom, grid.top)
    return nothing
end

@inline function surface!(i, j, ζ, h, B)
    @inbounds ζ[i, j] = h[i, j] + B[i, j]
    return nothing
end

@parallel_indices (ix, iy) function surface_kernel!(ζ, h, B)
    surface!(ix, iy, ζ, h, B)
    return nothing
end

# Only strips outside the physical domain need rebuilding after h exchange.
# Include corners propagated by the directional MPI exchanges.
function refresh_surface_halos!(state, grid)
    (; h, ζ, B) = state
    nx, ny = size(h)
    ilo, ihi, jlo, jhi = grid.ilo, grid.ihi, grid.jlo, grid.jhi
    if ilo > 1
        @launch_points (1:ilo-1, 1:ny) surface!(ζ, h, B)
    end
    if ihi < nx
        @launch_points (ihi+1:nx, 1:ny) surface!(ζ, h, B)
    end
    if jlo > 1
        @launch_points (ilo:ihi, 1:jlo-1) surface!(ζ, h, B)
    end
    if jhi < ny
        @launch_points (ilo:ihi, jhi+1:ny) surface!(ζ, h, B)
    end
    return nothing
end

function initialize_halos!(state, grid)
    synchronize_backend()
    if grid.use_mpi
        exchange_halos!(state, grid, (:h, :Vx, :Vy, :qx, :qy))
        @launch_points (1:size(state.h, 1), 1:size(state.h, 2)) surface!(state.ζ, state.h, state.B)
    end
    return nothing
end

function step!(state, p, grid, Δt)
    (; h, B, ζ, Vx, Vy, qx, qy, qxc, qyc, qxv, qyv,
       dVxx, dVxy, dVyx, dVyy) = state
    dx, _dx, dy, _dy = grid.dx, grid._dx, grid.dy, grid._dy
    nx, ny = size(h)
    ilo, ihi, jlo, jhi = grid.ilo, grid.ihi, grid.jlo, grid.jhi
    left, right, bottom, top = grid.left, grid.right, grid.bottom, grid.top
    bw = grid.boundary_width

    # Strictly exclude physical normal walls from the arithmetic kernels.
    # Internal MPI faces remain in the ranges on both neighboring ranks.
    xlo, xhi = ilo + Int(left), ihi + 1 - Int(right)
    ylo, yhi = jlo + Int(bottom), jhi + 1 - Int(top)

    @launch_points (1:nx, 1:ny) cell_averages!(qx, qy, Vx, Vy, qxc, qyc, dVxx, dVyy)
    # Only compute cross terms that the physical momentum updates consume.
    # Their wall values are set separately to avoid per-cell branches.
    @launch_points (xlo:xhi, ylo-1:yhi-1) cross_x!(qx, Vy, qxv, dVyx)
    @launch_points (xlo-1:xhi-1, ylo:yhi) cross_y!(qy, Vx, qyv, dVxy)
    if left
        @launch_points (ilo:ilo, ylo-1:yhi-1) zero_pair!(qxv, dVyx)
    end
    if right
        @launch_points (ihi+1:ihi+1, ylo-1:yhi-1) zero_pair!(qxv, dVyx)
    end
    if bottom
        @launch_points (xlo-1:xhi-1, jlo:jlo) zero_pair!(qyv, dVxy)
    end
    if top
        @launch_points (xlo-1:xhi-1, jhi+1:jhi+1) zero_pair!(qyv, dVxy)
    end

    if grid.hide_communication
        ranges_q = flux_ranges(state)
        cpu_overlap!(ranges_q, bw, grid.cpu_plans[1], grid.comm) do region
            @parallel region velocity_flux_hidden!(
                Vx, Vy, qx, qy, h, ζ, qxc, qyc, qxv, qyv, dVxx, dVxy, dVyx, dVyy,
                Δt, p.g, dx, dy, _dx, _dy, ilo, ihi, jlo, jhi, left, right, bottom, top)
        end
        cpu_overlap!((1:nx, 1:ny, 1:1), bw, grid.cpu_plans[2], grid.comm) do region
            @parallel region depth_surface_hidden!(
                h, ζ, B, qx, qy, Δt, _dx, _dy, ilo, ihi, jlo, jhi)
        end
    else
        @launch_points (xlo:xhi, jlo:jhi) velocity_flux_x!(
            Vx, qx, h, ζ, qxc, qyv, dVxx, dVxy, Δt, p.g, dx, dy, _dx)
        @launch_points (ilo:ihi, ylo:yhi) velocity_flux_y!(
            Vy, qy, h, ζ, qxv, qyc, dVyx, dVyy, Δt, p.g, dx, dy, _dy)
        if left
            @launch_points (ilo:ilo, jlo:jhi) zero_pair!(Vx, qx)
        end
        if right
            @launch_points (ihi+1:ihi+1, jlo:jhi) zero_pair!(Vx, qx)
        end
        if bottom
            @launch_points (ilo:ihi, jlo:jlo) zero_pair!(Vy, qy)
        end
        if top
            @launch_points (ilo:ihi, jhi+1:jhi+1) zero_pair!(Vy, qy)
        end
        if grid.use_mpi
            exchange_halos!(state, grid, (:qx, :qy, :Vx, :Vy))
        end
        @launch_points (ilo:ihi, jlo:jhi) depth_surface!(h, ζ, B, qx, qy, Δt, _dx, _dy)
        if grid.use_mpi
            exchange_halos!(state, grid, (:h,))
        end
    end
    if grid.use_mpi
        refresh_surface_halos!(state, grid)
    end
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


