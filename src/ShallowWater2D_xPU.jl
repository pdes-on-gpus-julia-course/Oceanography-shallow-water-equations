module ShallowWater2D

export initialize_state, compute_timestep, step!

const USE_GPU = false

using ParallelStencil

# Keep bounds checks enabled while validating the CPU/GPU implementations.
@static if USE_GPU
    using CUDA
end

@static if USE_GPU
    @init_parallel_stencil(CUDA, Float64, 2, inbounds=false)
else
    @init_parallel_stencil(Threads, Float64, 2, inbounds=false)
end


function initialize_state(p)
    dx = p.lx / p.nx
    _dx = 1 / dx
    dy = p.ly / p.ny
    _dy = 1 / dy
    xc = LinRange(-p.lx / 2 + dx / 2, p.lx / 2 - dx / 2, p.nx)
    yc = LinRange(-p.ly / 2 + dy / 2, p.ly / 2 - dy / 2, p.ny)

    nx, ny = p.nx, p.ny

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
    grid = (; dx, _dx, dy, _dy, xc, yc)
    return state, grid
end

function compute_timestep(state, p, grid, t)
    c = sqrt(p.g * maximum(state.h))
    Δt = p.cfl / ((maximum(abs, state.Vx) + c) / grid.dx +
                   (maximum(abs, state.Vy) + c) / grid.dy)
    return min(Δt, p.ttot - t)
end

@parallel_indices (ix, iy) function update_hx!(hx, h)
    hx[ix, iy] = 0.5 * (h[ix, iy] + h[ix + 1, iy])
    return nothing
end

@parallel_indices (ix, iy) function update_hy!(hy, h)
    hy[ix, iy] = 0.5 * (h[ix, iy] + h[ix, iy + 1])
    return nothing
end

@parallel_indices (ix, iy) function update_qxc_qyc!(qxc, qyc, qx, qy)
    qxc[ix, iy] = 0.5 * (qx[ix, iy] + qx[ix + 1, iy])
    qyc[ix, iy] = 0.5 * (qy[ix, iy] + qy[ix, iy + 1])
    return nothing
end

@parallel_indices (ix, iy) function update_qxv!(qxv, qx)
    qxv[ix, iy] = 0.5 * (qx[ix, iy] + qx[ix, iy + 1])
    return nothing
end

@parallel_indices (ix, iy) function update_qyv!(qyv, qy)
    qyv[ix, iy] = 0.5 * (qy[ix, iy] + qy[ix + 1, iy])
    return nothing
end

@parallel_indices (ix, iy) function update_dVxx_dVyy!(dVxx, dVyy, Vx, Vy)
    dVxx[ix, iy] = Vx[ix + 1, iy] - Vx[ix, iy]
    dVyy[ix, iy] = Vy[ix, iy + 1] - Vy[ix, iy]
    return nothing
end

@parallel_indices (ix, iy) function update_dVxy_dVyx!(dVxy, dVyx, Vx, Vy)
    dVxy[ix, iy + 1] = Vx[ix + 1, iy + 1] - Vx[ix + 1, iy]
    dVyx[ix + 1, iy] = Vy[ix + 1, iy + 1] - Vy[ix, iy + 1]
    return nothing
end

@parallel_indices (ix, iy) function update_Vx!(
    qxc, qyv, dVxx, dVxy, Vx, hx, ζ, Δt, dx, dy, g, _dx
)
    Vx[ix + 1, iy] -= Δt * (
        (max(qxc[ix, iy], 0) * dVxx[ix, iy] +
         min(qxc[ix + 1, iy], 0) * dVxx[ix + 1, iy]) /
        (hx[ix, iy] * dx) +

        (max(qyv[ix, iy], 0) * dVxy[ix, iy] +
         min(qyv[ix, iy + 1], 0) * dVxy[ix, iy + 1]) /
        (hx[ix, iy] * dy) +

        g * (ζ[ix + 1, iy] - ζ[ix, iy]) * _dx
    )
    return nothing
end

@parallel_indices (ix, iy) function update_Vy!(
    qyc, qxv, dVyy, dVyx, Vy, hy, ζ, Δt, dx, dy, g, _dy
)
    Vy[ix, iy + 1] -= Δt * (
        (max(qxv[ix, iy], 0) * dVyx[ix, iy] +
         min(qxv[ix + 1, iy], 0) * dVyx[ix + 1, iy]) / (hy[ix, iy] * dx) +

        (max(qyc[ix, iy], 0) * dVyy[ix, iy] +
         min(qyc[ix, iy + 1], 0) * dVyy[ix, iy + 1]) / (hy[ix, iy] * dy) +

        g * (ζ[ix, iy + 1] - ζ[ix, iy]) * _dy
    )

    return nothing
end

@parallel_indices (ix, iy) function update_qx!(qx, Vx, h)
    qx[ix + 1, iy] = (
        max(Vx[ix + 1, iy], 0) * h[ix, iy] +
        min(Vx[ix + 1, iy], 0) * h[ix + 1, iy]
    )

    return nothing
end

@parallel_indices (ix, iy) function update_qy!(qy, Vy, h)
    qy[ix, iy + 1] = (
        max(Vy[ix, iy + 1], 0) * h[ix, iy] +
        min(Vy[ix, iy + 1], 0) * h[ix, iy + 1]
    )

    return nothing
end

@parallel_indices (ix, iy) function update_ζ!(h, qx, qy, _dx, _dy, ζ, B, Δt)
    h[ix, iy] -= Δt * (
        (qx[ix + 1, iy] - qx[ix, iy]) * _dx +
        (qy[ix, iy + 1] - qy[ix, iy]) * _dy
    )
    ζ[ix, iy] = h[ix, iy] + B[ix, iy]
    return nothing
end

function step!(state, p, grid, Δt)
    (; h, B, ζ, Vx, Vy, qx, qy, hx, hy, qxc, qyc, qxv, qyv,
       dVxx, dVxy, dVyx, dVyy) = state

    dx, _dx = grid.dx, grid._dx
    dy, _dy = grid.dy, grid._dy
    g = p.g
    nx, ny = size(h)

    # 1. Intermediate fields, using the state at the start of the timestep.
    @parallel (1:(nx - 1), 1:ny) update_hx!(hx, h)
    @parallel (1:nx, 1:(ny - 1)) update_hy!(hy, h)
    @parallel (1:nx, 1:ny) update_qxc_qyc!(qxc, qyc, qx, qy)
    @parallel (1:(nx + 1), 1:(ny - 1)) update_qxv!(qxv, qx)
    @parallel (1:(nx - 1), 1:(ny + 1)) update_qyv!(qyv, qy)
    @parallel (1:nx, 1:ny) update_dVxx_dVyy!(dVxx, dVyy, Vx, Vy)
    @parallel (1:(nx - 1), 1:(ny - 1)) update_dVxy_dVyx!(dVxy, dVyx, Vx, Vy)

    # 2. Interior velocities, using the stored differences from phase 1.
    @parallel (1:(nx - 1), 1:ny) update_Vx!(
        qxc, qyv, dVxx, dVxy, Vx, hx, ζ, Δt, dx, dy, g, _dx
    )
    @parallel (1:nx, 1:(ny - 1)) update_Vy!(
        qyc, qxv, dVyy, dVyx, Vy, hy, ζ, Δt, dx, dy, g, _dy
    )

    # 3. Interior fluxes, using the updated velocities and the old depth.
    @parallel (1:(nx - 1), 1:ny) update_qx!(qx, Vx, h)
    @parallel (1:nx, 1:(ny - 1)) update_qy!(qy, Vy, h)

    # 4. Depth and surface elevation, after both flux components are ready.
    @parallel (1:nx, 1:ny) update_ζ!(h, qx, qy, _dx, _dy, ζ, B, Δt)

    return nothing
end

end # module
