# xPU + MPI implementation of the 2D Shallow Water Equations.
# First xPU optimizations:
#  - Use a Cartesian grid of MPI processes instead of 1D decomposition.
#  - Currently we compute cells per process to handle arbitrary global resolutions and numbers of processes.
#    ImplicitGlobalGrid.jl is used to manage the Cartesian communicator and halo exchanges.

module ShallowWater2D_xPU_MPI

# Same compile-time switch as homework 6. Restart Julia to change backend.
const USE_GPU = parse(Bool, get(ENV, "USE_GPU", "false"))
@static if USE_GPU
    using CUDA
end

using ParallelStencil
@static if USE_GPU
    @init_parallel_stencil(CUDA, Float64, 2, inbounds=true) 
    CUDA.allowscalar(false)
else
    @init_parallel_stencil(Threads, Float64, 2, inbounds=true) 
end

using MPI
using ImplicitGlobalGrid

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

        # With reorder=0 below, Cartesian ranks follow MPI's row-major order:
        # rank = cx * Py + cy. Determine local sizes before IGG initialization.
        rank = MPI.Comm_rank(MPI.COMM_WORLD)
        cx = rank ÷ Py
        cy = rank % Py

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

        # IGG creates the Cartesian communicator
        rank, dims, nprocs, coords, comm = init_global_grid(nx, ny, 1; dimx=Px, dimy=Py, dimz=1, periodx=0, periody=0, reorder=0, init_MPI=false, select_device=false)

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
    hx = @zeros(nx - 1, ny)
    hy = @zeros(nx, ny - 1)
    qxc = @zeros(nx, ny)
    qyc = @zeros(nx, ny)
    qxv = @zeros(nx + 1, ny - 1)
    qyv = @zeros(nx - 1, ny + 1)
    dVxx = @zeros(nx, ny)
    dVxy = @zeros(nx - 1, ny + 1)
    dVyx = @zeros(nx + 1, ny - 1)
    dVyy = @zeros(nx, ny)


    state = (; h, B, ζ, Vx, Vy, qx, qy, hx, hy, qxc, qyc, qxv, qyv,
              dVxx, dVxy, dVyx, dVyy)
    cpu_plans = if !USE_GPU && hide_communication
        (cpu_halo_plan(h, comm, (qx, qy, Vx, Vy)), cpu_halo_plan(h, comm, (h,)))
    else
        nothing
    end
    grid = (; cpu_plans, dx, _dx, dy, _dy, xc, yc, use_mpi, me=rank, nprocs, comm,
             offset_x, offset_y, ilo, ihi, jlo, jhi, left, right, bottom, top,
             hide_communication, boundary_width)

    return state, grid
end

function synchronize_backend()
    @static if USE_GPU
        CUDA.synchronize()
    end
    return nothing
end

@views function compute_timestep(state, p, grid, t)

    ir = grid.ilo:grid.ihi  # physical x coordinates (exludes halo)
    jr = grid.jlo:grid.jhi  # physical y coordinates (exludes halo)

    maxima = [ maximum(state.h[ir, jr]),  # maximum profoundness in physical domain
               maximum(abs, state.Vx[grid.ilo:grid.ihi+1, jr]),  # maximum x-velocity in physical domain
               maximum(abs, state.Vy[ir, grid.jlo:grid.jhi+1]) ] # maximum y-velocity in physical domain

    if grid.use_mpi
        maxima = MPI.Allreduce(maxima, MPI.MAX, grid.comm)
    end

    c = sqrt(p.g * maxima[1])
    Δt = p.cfl / ((maxima[2] + c) / grid.dx + (maxima[3] + c) / grid.dy)

    return min(Δt, p.ttot - t)
end

# All reads here precede the in-place velocity updates, just as in the serial code.
@parallel_indices (ix, iy) function compute_averages!(
    h, qx, qy, Vx, Vy,
    hx, hy, qxc, qyc, qxv, qyv, dVxx, dVxy, dVyx, dVyy,
    nx, ny, ilo, ihi, jlo, jhi, left, right, bottom, top)

    # update hx and hy
    if ix <= nx - 1 && iy <= ny
        hx[ix, iy] = 0.5 * (h[ix, iy] + h[ix+1, iy])
    end
    if ix <= nx && iy <= ny - 1
        hy[ix, iy] = 0.5 * (h[ix, iy] + h[ix, iy+1])
    end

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

@parallel_indices (ix, iy) function update_Vx!(Vx, ζ, hx, qxc, qyv, dVxx, dVxy,
        Δt, g, dx, dy, _dx, nx, ilo, ihi, jlo, jhi, left, right)
    if 2 <= ix <= nx && ilo <= ix <= ihi + 1 && jlo <= iy <= jhi
        if (left && ix == ilo) || (right && ix == ihi + 1)
            Vx[ix, iy] = 0.0
        else
            i = ix - 1
            Vx[ix, iy] -= Δt * (
                (max(qxc[i, iy], 0) * dVxx[i, iy] +
                 min(qxc[i+1, iy], 0) * dVxx[i+1, iy]) / (hx[i, iy] * dx) +
                (max(qyv[i, iy], 0) * dVxy[i, iy] +
                 min(qyv[i, iy+1], 0) * dVxy[i, iy+1]) / (hx[i, iy] * dy) +
                g * (ζ[i+1, iy] - ζ[i, iy]) * _dx)
        end
    end
    return nothing
end

@parallel_indices (ix, iy) function update_Vy!(Vy, ζ, hy, qxv, qyc, dVyx, dVyy,
        Δt, g, dx, dy, _dy, ny, ilo, ihi, jlo, jhi, bottom, top)
    if ilo <= ix <= ihi && 2 <= iy <= ny && jlo <= iy <= jhi + 1
        if (bottom && iy == jlo) || (top && iy == jhi + 1)
            Vy[ix, iy] = 0.0
        else
            j = iy - 1
            Vy[ix, iy] -= Δt * (
                (max(qxv[ix, j], 0) * dVyx[ix, j] +
                 min(qxv[ix+1, j], 0) * dVyx[ix+1, j]) / (hy[ix, j] * dx) +
                (max(qyc[ix, j], 0) * dVyy[ix, j] +
                 min(qyc[ix, j+1], 0) * dVyy[ix, j+1]) / (hy[ix, j] * dy) +
                g * (ζ[ix, j+1] - ζ[ix, j]) * _dy)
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

@parallel_indices (ix, iy) function update_h!(h, qx, qy, Δt, _dx, _dy, ilo, ihi, jlo, jhi)
    if ilo <= ix <= ihi && jlo <= iy <= jhi
        h[ix, iy] -= Δt * ((qx[ix+1, iy] - qx[ix, iy]) * _dx +
                           (qy[ix, iy+1] - qy[ix, iy]) * _dy)
    end
    return nothing
end

# Three ranges are required by the GPU splitter; the last keeps execution 2D.
flux_ranges(state) = (1:(size(state.h, 1)-1), 1:(size(state.h, 2)-1), 1:1)

function launch_fluxes!(qx, qy, state, grid, ranges)
    nx, ny = size(state.h)
    @parallel ranges update_q!(qx, qy, state.Vx, state.Vy, state.h,
        nx, ny, grid.ilo, grid.ihi, grid.jlo, grid.jhi,
        grid.left, grid.right, grid.bottom, grid.top)
    return nothing
end

@parallel_indices (ix, iy) function update_surface!(ζ, h, B)
    ζ[ix, iy] = h[ix, iy] + B[ix, iy]
    return nothing
end

function initialize_halos!(state, grid)
    synchronize_backend()
    if grid.use_mpi
        update_halo!(state.h, state.Vx, state.Vy, state.qx, state.qy)
        @parallel (1:size(state.h, 1), 1:size(state.h, 2)) update_surface!(state.ζ, state.h, state.B)
    end
    return nothing
end

@views function step!(state, p, grid, Δt)
    (; h, B, ζ, Vx, Vy, qx, qy, hx, hy, qxc, qyc, qxv, qyv,
       dVxx, dVxy, dVyx, dVyy) = state
    dx, _dx, dy, _dy = grid.dx, grid._dx, grid.dy, grid._dy
    nx, ny = size(h)
    ilo, ihi, jlo, jhi = grid.ilo, grid.ihi, grid.jlo, grid.jhi
    left, right, bottom, top = grid.left, grid.right, grid.bottom, grid.top
    bw = grid.boundary_width
    @parallel (1:nx+1, 1:ny+1) compute_averages!(
        h, qx, qy, Vx, Vy,
        hx, hy, qxc, qyc, qxv, qyv, dVxx, dVxy, dVyx, dVyy,
        nx, ny, ilo, ihi, jlo, jhi, left, right, bottom, top)
    @parallel (1:nx, 1:ny) update_Vx!(Vx, ζ, hx, qxc, qyv, dVxx, dVxy,
        Δt, p.g, dx, dy, _dx, nx, ilo, ihi, jlo, jhi, left, right)
    @parallel (1:nx, 1:ny) update_Vy!(Vy, ζ, hy, qxv, qyc, dVyx, dVyy,
        Δt, p.g, dx, dy, _dy, ny, ilo, ihi, jlo, jhi, bottom, top)

    if grid.hide_communication
        # Only q is being written here. The velocity kernels have completed.
        ranges_q = flux_ranges(state)
        @static if USE_GPU
            @hide_communication bw begin
                @parallel ranges_q update_q!(qx, qy, Vx, Vy, h,
                    nx, ny, ilo, ihi, jlo, jhi, left, right, bottom, top)
                update_halo!(qx, qy, Vx, Vy)
            end
            # h reads only completed discharges; each thread writes one cell.
            @hide_communication bw begin
                @parallel (1:nx, 1:ny, 1:1) update_h!(h, qx, qy, Δt, _dx, _dy, ilo, ihi, jlo, jhi)
                update_halo!(h)
            end
        else
            cpu_overlap!(ranges_q, bw, grid.cpu_plans[1], grid.comm) do region
                @parallel region update_q!(qx, qy, Vx, Vy, h,
                    nx, ny, ilo, ihi, jlo, jhi, left, right, bottom, top)
            end
            cpu_overlap!((1:nx, 1:ny, 1:1), bw, grid.cpu_plans[2], grid.comm) do region
                @parallel region update_h!(h, qx, qy, Δt, _dx, _dy, ilo, ihi, jlo, jhi)
            end
        end
    else
        launch_fluxes!(qx, qy, state, grid, (1:nx, 1:ny, 1:1))
        if grid.use_mpi
            update_halo!(qx, qy, Vx, Vy)
        end
        @parallel (1:nx, 1:ny) update_h!(h, qx, qy, Δt, _dx, _dy, ilo, ihi, jlo, jhi)
        if grid.use_mpi
            update_halo!(h)
        end
    end
    # Rebuild the surface on halos too; no separate ζ or static B exchange.
    @parallel (1:nx, 1:ny) update_surface!(ζ, h, B)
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
    if grid.use_mpi
        finalize_global_grid(; finalize_MPI=finalize_mpi)
    end
    return nothing
end

end # module
