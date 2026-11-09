module ShallowWater2D

export initialize_state, compute_timestep, step!

const USE_GPU = false
@static if USE_GPU
    using CUDA
end
using ParallelStencil
using ParallelStencil.FiniteDifferences2D
@static if USE_GPU
    @init_parallel_stencil(CUDA, Float64, 2, inbounds=false)  # change to true when will work
else
    @init_parallel_stencil(Threads, Float64, 2, inbounds=false) # change to true when will work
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


@parallel_indices (ix,iy) function update_hx!(hx,h)
    hx[ix,iy] =  0.5 * (h[ix,iy] +  h[ix+1,iy])
    return nothing
end

@parallel_indices (ix,iy) function update_hy!(hy,h)
    hy[ix,iy] =  0.5 * (h[ix,iy] +  h[ix,iy+1])
    return nothing
end

@parallel_indices (ix,iy) function update_qxc_qyc!(qxc,qyc,qx,qy)
    qxc[ix,iy] = 0.5 * (qx[ix,iy] + qx[ix+1,iy])
    qyc[ix,iy] = 0.5 * (qy[ix,iy] + qy[ix,iy+1])
    return nothing
end

@parallel_indices (ix,iy) function update_qxv_qyv!(qxv,qyv,qx,qy)
    qxv[ix,iy] = 0.5 * (qx[ix,iy] + qx[ix,iy+1])
    qyv[ix,iy] = 0.5 * (qy[ix,iy] + qy[ix+1,iy])
    return nothing
end

@parallel_indices (ix,iy) function update_dVxx_dVyy(dVxx,dVyy,Vx,Vy)
    dVxx[ix,iy] = Vx[ix+1,iy] - Vx[ix,iy]
    dVyy[ix,iy] = Vy[ix,iy+1] - Vy[ix,iy]
    return nothing
end
    
@parallel_indices (ix,iy) function update_dVxy_dVyx(dVxy,dVyx,Vx,Vy)
    dVxy[ix, iy+1] = Vx[ix+1, iy+1] - Vx[ix+1, iy]
    dVyx[ix+1, iy] = Vy[ix+1, iy+1] - Vy[ix, iy+1]
    return nothing
end

@views function step!(state, p, grid, Δt)
    (; h, B, ζ, Vx, Vy, qx, qy, hx, hy, qxc, qyc, qxv, qyv,
       dVxx, dVxy, dVyx, dVyy) = state

    dx, _dx = grid.dx, grid._dx
    dy, _dy = grid.dy, grid._dy
    g = p.g

    @parallel (1:nx-1,:) update_hx!(hx,h)
    @parallel (:,1:ny-1) update_hy!(hy,h)
    # @. hx   = 0.5 * (h[1:end-1, :] + h[2:end, :])
    # @. hy   = 0.5 * (h[:, 1:end-1] + h[:, 2:end])
    @. qxc  = 0.5 * (qx[1:end-1, :] + qx[2:end, :])
    @. qyc  = 0.5 * (qy[:, 1:end-1] + qy[:, 2:end])
    @. qxv  = 0.5 * (qx[:, 1:end-1] + qx[:, 2:end])
    @. qyv  = 0.5 * (qy[1:end-1, :] + qy[2:end, :])
    @. dVxx = Vx[2:end, :] - Vx[1:end-1, :]
    @. dVyy = Vy[:, 2:end] - Vy[:, 1:end-1]
    @. dVxy[:, 2:end-1] = Vx[2:end-1, 2:end] - Vx[2:end-1, 1:end-1]
    @. dVyx[2:end-1, :] = Vy[2:end, 2:end-1] - Vy[1:end-1, 2:end-1]

    @. Vx[2:end-1, :] -= Δt * (
        (max(qxc[1:end-1, :], 0) * dVxx[1:end-1, :] +
         min(qxc[2:end, :], 0) * dVxx[2:end, :]) / (hx * dx) +
        (max(qyv[:, 1:end-1], 0) * dVxy[:, 1:end-1] +
         min(qyv[:, 2:end], 0) * dVxy[:, 2:end]) / (hx * dy) +
        g * (ζ[2:end, :] - ζ[1:end-1, :]) * _dx
    )

    @. Vy[:, 2:end-1] -= Δt * (
        (max(qxv[1:end-1, :], 0) * dVyx[1:end-1, :] +
         min(qxv[2:end, :], 0) * dVyx[2:end, :]) / (hy * dx) +
        (max(qyc[:, 1:end-1], 0) * dVyy[:, 1:end-1] +
         min(qyc[:, 2:end], 0) * dVyy[:, 2:end]) / (hy * dy) +
        g * (ζ[:, 2:end] - ζ[:, 1:end-1]) * _dy
    )

    @. qx[2:end-1, :] = (
        max(Vx[2:end-1, :], 0) * h[1:end-1, :] +
        min(Vx[2:end-1, :], 0) * h[2:end, :]
    )
    @. qy[:, 2:end-1] = (
        max(Vy[:, 2:end-1], 0) * h[:, 1:end-1] +
        min(Vy[:, 2:end-1], 0) * h[:, 2:end]
    )

    @. h -= Δt * (
        (qx[2:end, :] - qx[1:end-1, :]) * _dx +
        (qy[:, 2:end] - qy[:, 1:end-1]) * _dy
    )
    @. ζ = h + B

    return nothing
end

end # module
