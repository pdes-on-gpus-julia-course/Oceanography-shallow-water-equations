module ShallowWater2D

export initialize_state, compute_timestep, step!

function initialize_state(p)
    # Grid
    dx  = p.lx / p.nx
    _dx = 1 / dx
    dy  = p.ly / p.ny
    _dy = 1 / dy
    xc  = LinRange(-p.lx/2 + dx/2, p.lx/2 - dx/2, p.nx)
    yc  = LinRange(-p.ly/2 + dy/2, p.ly/2 - dy/2, p.ny)

    nx, ny = p.nx, p.ny

    # Physical state: initialized to zero
    h  = zeros(nx, ny)
    B  = zeros(nx, ny)
    ζ  = zeros(nx, ny)
    Vx = zeros(nx+1, ny)
    Vy = zeros(nx, ny+1)
    qx = zeros(nx+1, ny)
    qy = zeros(nx, ny+1)

    # Depth on interior faces
    hx = zeros(nx-1, ny)
    hy = zeros(nx, ny-1)

    # Discharge averages at cell centres and vertices
    qxc = zeros(nx, ny)
    qyc = zeros(nx, ny)
    qxv = zeros(nx+1, ny-1)
    qyv = zeros(nx-1, ny+1)

    # Velocity differences
    dVxx = zeros(nx, ny)
    dVxy = zeros(nx-1, ny+1)
    dVyx = zeros(nx+1, ny-1)
    dVyy = zeros(nx, ny)

    state = (; h, B, ζ, Vx, Vy, qx, qy, hx, hy, qxc, qyc, qxv, qyv,
              dVxx, dVxy, dVyx, dVyy)
    grid = (; dx, _dx, dy, _dy, xc, yc)
    return state, grid
end

function compute_timestep(s, p, grid, t)
    # Same CFL condition as in the original template
    c = sqrt(p.g * maximum(s.h))
    Δt = p.cfl / ((maximum(abs, s.Vx) + c) / grid.dx +
                   (maximum(abs, s.Vy) + c) / grid.dy)
    return min(Δt, p.ttot - t)
end

@views function step!(s, p, grid, Δt)

    (; h, B, ζ, Vx, Vy, qx, qy, hx, hy, qxc, qyc, qxv, qyv,
       dVxx, dVxy, dVyx, dVyy) = s
    
    dx, _dx = grid.dx, grid._dx
    dy, _dy = grid.dy, grid._dy
    g = p.g

    # Momentum balance: face depths, averaged discharges and velocity differences
    @. hx   = 0.5 * (h[1:end-1, :] + h[2:end, :])
    @. hy   = 0.5 * (h[:, 1:end-1] + h[:, 2:end])
    @. qxc  = 0.5 * (qx[1:end-1, :] + qx[2:end, :])
    @. qyc  = 0.5 * (qy[:, 1:end-1] + qy[:, 2:end])
    @. qxv  = 0.5 * (qx[:, 1:end-1] + qx[:, 2:end])
    @. qyv  = 0.5 * (qy[1:end-1, :] + qy[2:end, :])
    @. dVxx = Vx[2:end, :] - Vx[1:end-1, :]
    @. dVyy = Vy[:, 2:end] - Vy[:, 1:end-1]
    @. dVxy[:, 2:end-1] = Vx[2:end-1, 2:end] - Vx[2:end-1, 1:end-1]
    @. dVyx[2:end-1, :] = Vy[2:end, 2:end-1] - Vy[1:end-1, 2:end-1]

    # 1. Update x-velocity
    @. Vx[2:end-1, :] -= Δt * (
        (max(qxc[1:end-1, :], 0) * dVxx[1:end-1, :] +
         min(qxc[2:end, :], 0) * dVxx[2:end, :]) / (hx * dx) +
        (max(qyv[:, 1:end-1], 0) * dVxy[:, 1:end-1] +
         min(qyv[:, 2:end], 0) * dVxy[:, 2:end]) / (hx * dy) +
        g * (ζ[2:end, :] - ζ[1:end-1, :]) * _dx
    )

    # 2. Update y-velocity
    @. Vy[:, 2:end-1] -= Δt * (
        (max(qxv[1:end-1, :], 0) * dVyx[1:end-1, :] +
         min(qxv[2:end, :], 0) * dVyx[2:end, :]) / (hy * dx) +
        (max(qyc[:, 1:end-1], 0) * dVyy[:, 1:end-1] +
         min(qyc[:, 2:end], 0) * dVyy[:, 2:end]) / (hy * dy) +
        g * (ζ[:, 2:end] - ζ[:, 1:end-1]) * _dy
    )

    # 3-4. Update discharges using the upwind depth
    @. qx[2:end-1, :] = (
        max(Vx[2:end-1, :], 0) * h[1:end-1, :] +
        min(Vx[2:end-1, :], 0) * h[2:end, :]
    )
    @. qy[:, 2:end-1] = (
        max(Vy[:, 2:end-1], 0) * h[:, 1:end-1] +
        min(Vy[:, 2:end-1], 0) * h[:, 2:end]
    )

    # 5. Mass balance and free surface
    @. h -= Δt * (
        (qx[2:end, :] - qx[1:end-1, :]) * _dx +
        (qy[:, 2:end] - qy[:, 1:end-1]) * _dy
    )
    @. ζ = h + B

    return nothing
end

end # module
