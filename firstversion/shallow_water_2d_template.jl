using CairoMakie
using Printf

@views function shallow_water_2d()
    # physics
    lx   = 20.0            # domain width
    ly   = 20.0            # domain height
    g    = 1.0             # gravity acceleration

    # circular dam break: free surface ζ = ζi inside the radius R, ζ = ζo outside, water at rest
    ζi   = 1.0
    ζo   = 0.5
    R    = 2.5

    # bathymetry: Gaussian shoal of height Bs and radius σs centred at (xs, ys)
    Bs   = 0.5
    σs   = 2.0
    xs   = 5.0
    ys   = 0.0
    ttot = 20.0             # total time

    # numerics
    nx   = 255
    ny   = 255
    cfl  = 0.5
    nvis = 10

    # preprocessing
    dx = lx / nx
    _dx = 1 / dx
    dy = ly / ny
    _dy = 1 / dy
    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)

    # profile through the centre of the dam and the shoal
    iyp = clamp(round(Int, (ys + ly / 2) / dy + 0.5), 1, ny)

    # initialisation
    h    = zeros(nx, ny)       # water depth
    B    = zeros(nx, ny)       # bed elevation
    ζ    = zeros(nx, ny)       # free surface elevation ζ = h + B
    Vx   = zeros(nx+1, ny)     # x-velocity, zero on the left and right walls
    Vy   = zeros(nx, ny+1)     # y-velocity, zero on the bottom and top walls
    qx   = zeros(nx+1, ny)     # discharge q = h V, depth upwinded from the cell centres
    qy   = zeros(nx, ny+1)

    # depth on the interior faces (arithmetic average)
    hx   = zeros(nx-1, ny)
    hy   = zeros(nx, ny-1)

    # discharge averaged to the cell centres and to the vertices, advects the velocities
    qxc  = zeros(nx, ny)
    qyc  = zeros(nx, ny)
    qxv  = zeros(nx+1, ny-1)
    qyv  = zeros(nx-1, ny+1)

    # velocity differences, zero on the walls
    dVxx = zeros(nx, ny)
    dVxy = zeros(nx-1, ny+1)
    dVyx = zeros(nx+1, ny-1)
    dVyy = zeros(nx, ny)

    # velocity magnitude in the cell centres (visualisation)
    Vn   = zeros(nx, ny)

    # initial conditions
    @. B = Bs * exp(-((xc - xs)^2 + (yc' - ys)^2) / σs^2)
    @. ζ = ifelse(xc^2 + yc'^2 < R^2, ζi, ζo)
    @. h = ζ - B
    vol0 = sum(h) * dx * dy

    # make figure
    fig = Figure(size=(1000, 650))
    ax  = (Axis(fig[1, 1][1, 1]; aspect=DataAspect(), title="ζ"),
           Axis(fig[1, 2][1, 1]; aspect=DataAspect(), title="|V|"),
           Axis(fig[2, 1:2]; title=@sprintf("y = %1.2f", yc[iyp]), xlabel="x"))
    plt = (heatmap!(ax[1], xc, yc, ζ; colormap=:ice, colorrange=(ζo - 0.1, ζo + 0.2)),
           heatmap!(ax[2], xc, yc, Vn; colormap=:inferno, colorrange=(0, 0.5)),
           lines!(ax[3], xc, ζ[:, iyp]; label="ζ"))
    lines!(ax[3], xc, B[:, iyp]; color=:black, label="B")
    for i in 1:2
        contour!(ax[i], xc, yc, B; levels=[Bs / 2], color=:white, linestyle=:dash)
        Colorbar(fig[1, i][1, 2], plt[i])
    end
    ylims!(ax[3], 0, 1.1ζi)
    axislegend(ax[3]; position=:rt)
    rowsize!(fig.layout, 2, Relative(1 / 4))
    display(fig)

    # make animation
    anim = VideoStream(fig)

    # time loop
    t  = 0.0
    it = 0
    while t < ttot
        it += 1

        # time step: CFL condition with the fastest gravity wave
        c  = sqrt(g * maximum(h))
        Δt = cfl / ((maximum(abs, Vx) + c) / dx + (maximum(abs, Vy) + c) / dy)
        Δt = min(Δt, ttot - t)

        # momentum balance: advection with the discharge, momentum conserving (Stelling & Duinmeijer, 2003)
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

        # hint: upwind advection with the discharge averaged to the neighbouring cell centres (x) and vertices (y),
        # divided by the face depth hx, plus the gradient of the free surface ζ
        @. Vx[2:end-1, :] -= Δt * ( (max(qxc[1:end-1, :], 0) * dVxx[1:end-1, :] + min(qxc[2:end, :], 0) * dVxx[2:end, :]) / (hx * dx) + (max(qyv[:,1:end-1], 0) * dVxy[:,1:end-1] + min(qyv[:,2:end], 0) * dVxy[:,2:end]) / (hx * dy) + g*(ζ[2:end, :] - ζ[1:end-1, :]) * _dx )

        @. Vy[:, 2:end-1] -= Δt * ( (max(qxv[1:end-1, :], 0) * dVyx[1:end-1, :] + min(qxv[2:end, :], 0) * dVyx[2:end, :]) / (hy * dx) + (max(qyc[:,1:end-1], 0) * dVyy[:,1:end-1] + min(qyc[:,2:end], 0) * dVyy[:,2:end]) / (hy * dy) + g*(ζ[:, 2:end] - ζ[:, 1:end-1]) * _dy )

        # discharge with the new velocities, depth from the upwind cell
        # hint: select the depth of the upwind cell with max(V, 0) and min(V, 0)
        @. qx[2:end-1, :] = (max(Vx[2:end-1,:],0) * h[1:end-1, :] + min(Vx[2:end-1,:],0) * h[2:end, :])

        @. qy[:, 2:end-1] = (max(Vy[:,2:end-1],0) * h[:, 1:end-1] + min(Vy[:,2:end-1],0) * h[:, 2:end])

        # mass balance
        h -= Δt * ((qx[2:end, :] - qx[1:end-1, :]) * _dx + (qy[:,2:end] - qy[:,1:end-1]) * _dy)
        @. ζ  = h + B
        t += Δt

        # update figures
        if it % nvis == 0 || t >= ttot
            @printf("it = %d, t = %1.3f, min(h) = %1.3e, volume error = %1.3e\n", it, t, minimum(h), sum(h) * dx * dy / vol0 - 1)
            @. Vn = sqrt((0.5 * (Vx[1:end-1, :] + Vx[2:end, :]))^2 + (0.5 * (Vy[:, 1:end-1] + Vy[:, 2:end]))^2)
            plt[1][3] = ζ
            plt[2][3] = Vn
            plt[3][2] = ζ[:, iyp]
            display(fig)
            recordframe!(anim)
        end
    end
    save("shallow_water_2d.mp4", anim)
    return
end

shallow_water_2d()
