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

function initialize_state(p; use_mpi=false, hide_communication=false,
                          boundary_width=(8, 2))
    p.nx >= 3 && p.ny >= 3 || error("At least three cells per direction are required")
    nx, ny = p.nx, p.ny
    me, nprocs, offset = 0, 1, 0
    comm = nothing
    bottom, top = true, true
    if use_mpi
        # p.nx, p.ny always describe the GLOBAL physical problem.
        MPI.Initialized() || MPI.Init()
        nprocs = MPI.Comm_size(MPI.COMM_WORLD)
        hide_communication && nprocs == 1 && error("Communication hiding needs at least two MPI ranks")
        p.ny % nprocs == 0 || error("Global ny must be divisible by the MPI process count")
        p.ny ÷ nprocs >= 2 || error("Each slab needs at least two physical rows")
        ny = p.ny ÷ nprocs + 2
        me, dims, nprocs, coords, comm = init_global_grid(nx, ny, 1;
            dimx=1, dimy=nprocs, dimz=1, init_MPI=false, select_device=false)
        offset = coords[2] * (ny - 2)
        bottom, top = coords[2] == 0, coords[2] == dims[2] - 1
        dx, dy = p.lx / nx_g(), p.ly / (ny_g() - 2)
    else
        dx, dy = p.lx / nx, p.ly / ny
    end
    _dx, _dy = 1 / dx, 1 / dy
    jlo, jhi = use_mpi ? (2, ny - 1) : (1, ny)
    hide_communication && !use_mpi && error("Communication hiding requires use_mpi=true")
    all(boundary_width .>= (1, 2)) || error("Boundary widths must be at least (1, 2)")
    if hide_communication
        nx > 2boundary_width[1] && ny - 1 > 2boundary_width[2] ||
            error("Local grid is too small for the requested communication boundary widths")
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

    # Index the original global LinRanges so initial conditions are identical,
    # including discontinuities. Only the exterior MPI ghost rows extrapolate.
    xc = LinRange(-p.lx / 2 + dx / 2, p.lx / 2 - dx / 2, p.nx)
    yc_global = LinRange(-p.ly / 2 + dy / 2, p.ly / 2 - dy / 2, p.ny)
    yc = use_mpi ? [begin
        jg = offset + j - 1
        1 <= jg <= p.ny ? yc_global[jg] : -p.ly / 2 + (jg - 0.5) * dy
    end for j in 1:ny] : yc_global
    state = (; h, B, ζ, Vx, Vy, qx, qy, hx, hy, qxc, qyc, qxv, qyv,
              dVxx, dVxy, dVyx, dVyy)
    cpu_plans = if !USE_GPU && hide_communication
        (cpu_halo_plan(h, comm, (qx, qy, Vx, Vy)), cpu_halo_plan(h, comm, (h,)))
    else
        nothing
    end
    grid = (; cpu_plans, dx, _dx, dy, _dy, xc, yc, use_mpi, me, nprocs, comm,
             offset, jlo, jhi, bottom, top, hide_communication, boundary_width)
    return state, grid
end

function synchronize_backend()
    @static if USE_GPU
        CUDA.synchronize()
    end
    return nothing
end

@views function compute_timestep(state, p, grid, t)
    jr = grid.jlo:grid.jhi
    maxima = [maximum(state.h[:, jr]), maximum(abs, state.Vx[:, jr]),
              maximum(abs, state.Vy[:, grid.jlo:grid.jhi+1])]
    if grid.use_mpi
        maxima = MPI.Allreduce(maxima, MPI.MAX, grid.comm)
    end
    c = sqrt(p.g * maxima[1])
    Δt = p.cfl / ((maxima[2] + c) / grid.dx + (maxima[3] + c) / grid.dy)
    return min(Δt, p.ttot - t)
end

# All reads here precede the in-place velocity updates, just as in the serial code.
@parallel_indices (ix, iy) function compute_averages!(h, qx, qy, Vx, Vy,
        hx, hy, qxc, qyc, qxv, qyv, dVxx, dVxy, dVyx, dVyy,
        nx, ny, jlo, jhi, bottom, top)
    if ix <= nx - 1 && iy <= ny
        hx[ix, iy] = 0.5 * (h[ix, iy] + h[ix+1, iy])
    end
    if ix <= nx && iy <= ny - 1
        hy[ix, iy] = 0.5 * (h[ix, iy] + h[ix, iy+1])
    end
    if ix <= nx && iy <= ny
        qxc[ix, iy] = 0.5 * (qx[ix, iy] + qx[ix+1, iy])
        qyc[ix, iy] = 0.5 * (qy[ix, iy] + qy[ix, iy+1])
        dVxx[ix, iy] = Vx[ix+1, iy] - Vx[ix, iy]
        dVyy[ix, iy] = Vy[ix, iy+1] - Vy[ix, iy]
    end
    if ix <= nx + 1 && iy <= ny - 1
        qxv[ix, iy] = 0.5 * (qx[ix, iy] + qx[ix, iy+1])
        if 2 <= ix <= nx
            dVyx[ix, iy] = Vy[ix, iy+1] - Vy[ix-1, iy+1]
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
                                             Δt, g, dx, dy, _dx, nx, jlo, jhi)
    if 2 <= ix <= nx && jlo <= iy <= jhi
        i = ix - 1
        Vx[ix, iy] -= Δt * (
            (max(qxc[i, iy], 0) * dVxx[i, iy] +
             min(qxc[i+1, iy], 0) * dVxx[i+1, iy]) / (hx[i, iy] * dx) +
            (max(qyv[i, iy], 0) * dVxy[i, iy] +
             min(qyv[i, iy+1], 0) * dVxy[i, iy+1]) / (hx[i, iy] * dy) +
            g * (ζ[i+1, iy] - ζ[i, iy]) * _dx)
    end
    return nothing
end

@parallel_indices (ix, iy) function update_Vy!(Vy, ζ, hy, qxv, qyc, dVyx, dVyy,
        Δt, g, dx, dy, _dy, nx, ny, jlo, jhi, bottom, top)
    if ix <= nx && 2 <= iy <= ny
        if !((bottom && iy == jlo) || (top && iy == jhi + 1))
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
                                             nx, ny, jlo, jhi, bottom, top)
    if 2 <= ix <= nx && jlo <= iy <= jhi
        qx[ix, iy] = max(Vx[ix, iy], 0) * h[ix-1, iy] +
                     min(Vx[ix, iy], 0) * h[ix, iy]
    end
    # Offset normal faces by one: with launch rows 1:ny-1, a boundary width
    # of two contains BOTH overlap-2 cell send rows and overlap-3 face send rows.
    j = iy + 1
    if ix <= nx && 2 <= j <= ny
        if !((bottom && j == jlo) || (top && j == jhi + 1))
            qy[ix, j] = max(Vy[ix, j], 0) * h[ix, j-1] +
                        min(Vy[ix, j], 0) * h[ix, j]
        end
    end
    return nothing
end

@parallel_indices (ix, iy) function update_h!(h, qx, qy, Δt, _dx, _dy, nx, jlo, jhi)
    if ix <= nx && jlo <= iy <= jhi
        h[ix, iy] -= Δt * ((qx[ix+1, iy] - qx[ix, iy]) * _dx +
                           (qy[ix, iy+1] - qy[ix, iy]) * _dy)
    end
    return nothing
end

# Share the real flux kernel and its hiding ranges with the numerical tests.
flux_ranges(state) = (1:size(state.h, 1), 1:(size(state.h, 2)-1), 1:1)

function launch_fluxes!(qx, qy, state, grid, ranges)
    nx, ny = size(state.h)
    @parallel ranges update_q!(qx, qy, state.Vx, state.Vy, state.h,
        nx, ny, grid.jlo, grid.jhi, grid.bottom, grid.top)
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
    jlo, jhi, bottom, top = grid.jlo, grid.jhi, grid.bottom, grid.top
    bw = grid.boundary_width
    @parallel (1:nx+1, 1:ny+1) compute_averages!(h, qx, qy, Vx, Vy,
        hx, hy, qxc, qyc, qxv, qyv, dVxx, dVxy, dVyx, dVyy,
        nx, ny, jlo, jhi, bottom, top)
    @parallel (1:nx, 1:ny) update_Vx!(Vx, ζ, hx, qxc, qyv, dVxx, dVxy,
        Δt, p.g, dx, dy, _dx, nx, jlo, jhi)
    @parallel (1:nx, 1:ny) update_Vy!(Vy, ζ, hy, qxv, qyc, dVyx, dVyy,
        Δt, p.g, dx, dy, _dy, nx, ny, jlo, jhi, bottom, top)

    if grid.hide_communication
        # Only q is being written here. The velocity kernels have completed.
        # The GPU range splitter needs three entries; 1:1 keeps the launch 2D.
        ranges_q = flux_ranges(state)
        @static if USE_GPU
            @hide_communication bw begin
                @parallel ranges_q update_q!(qx, qy, Vx, Vy, h, nx, ny, jlo, jhi, bottom, top)
                update_halo!(qx, qy, Vx, Vy)
            end
            # h reads only completed discharges; each thread writes one cell.
            @hide_communication bw begin
                @parallel (1:nx, 1:ny, 1:1) update_h!(h, qx, qy, Δt, _dx, _dy, nx, jlo, jhi)
                update_halo!(h)
            end
        else
            cpu_overlap!(ranges_q, bw, grid.cpu_plans[1], grid.comm) do region
                @parallel region update_q!(qx, qy, Vx, Vy, h, nx, ny, jlo, jhi, bottom, top)
            end
            cpu_overlap!((1:nx, 1:ny, 1:1), bw, grid.cpu_plans[2], grid.comm) do region
                @parallel region update_h!(h, qx, qy, Δt, _dx, _dy, nx, jlo, jhi)
            end
        end
    else
        launch_fluxes!(qx, qy, state, grid, (1:nx, 1:ny, 1:1))
        if grid.use_mpi
            update_halo!(qx, qy, Vx, Vy)
        end
        @parallel (1:nx, 1:ny) update_h!(h, qx, qy, Δt, _dx, _dy, nx, jlo, jhi)
        if grid.use_mpi
            update_halo!(h)
        end
    end
    # Rebuild the surface on halos too; no separate ζ or static B exchange.
    @parallel (1:nx, 1:ny) update_surface!(ζ, h, B)
    return nothing
end

@views function volume(state, grid)
    v = sum(state.h[:, grid.jlo:grid.jhi]) * grid.dx * grid.dy
    return grid.use_mpi ? MPI.Allreduce(v, MPI.SUM, grid.comm) : v
end

@views function minimum_depth(state, grid)
    v = minimum(state.h[:, grid.jlo:grid.jhi])
    return grid.use_mpi ? MPI.Allreduce(v, MPI.MIN, grid.comm) : v
end

# Gather only when plotting/saving/testing. All ranks call; only rank 0 returns data.
@views function gather_state(state, p, grid; fields=(:h, :B, :ζ, :Vx, :Vy, :qx, :qy))
    if !grid.use_mpi
        return (; (name => Array(getproperty(state, name)) for name in fields)...)
    end
    values = map(fields) do name
        A = getproperty(state, name)
        # For y-faces, gather each slab's lower faces, then append the top wall.
        local_A = Array(A[:, grid.jlo:grid.jhi])
        global_A = grid.me == 0 ? zeros(size(A, 1), p.ny) : nothing
        gather!(local_A, global_A)
        if grid.me == 0 && name in (:Vy, :qy)
            global_A = hcat(global_A, zeros(p.nx))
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
