using CairoMakie
using Printf

@views function initialize_visualization(s, p, grid)
    xc, yc = grid.xc, grid.yc
    ζ, B = s.ζ, s.B
    dy = grid.dy
    iyp = clamp(round(Int, (p.ys + p.ly / 2) / dy + 0.5), 1, p.ny)
    Vn = zeros(p.nx, p.ny)

    # Original figure
    fig = Figure(size=(1000, 650))
    ax = (Axis(fig[1, 1][1, 1]; aspect=DataAspect(), title="ζ"),
          Axis(fig[1, 2][1, 1]; aspect=DataAspect(), title="|V|"),
          Axis(fig[2, 1:2]; title=@sprintf("y = %1.2f", yc[iyp]), xlabel="x"))
    plt = (heatmap!(ax[1], xc, yc, ζ; colormap=:ice,
                    colorrange=(p.ζo - 0.1, p.ζo + 0.2)),
           heatmap!(ax[2], xc, yc, Vn; colormap=:inferno, colorrange=(0, 0.5)),
           lines!(ax[3], xc, ζ[:, iyp]; label="ζ"))
    lines!(ax[3], xc, B[:, iyp]; color=:black, label="B")
    for i in 1:2
        contour!(ax[i], xc, yc, B; levels=[p.Bs / 2],
                 color=:white, linestyle=:dash)
        Colorbar(fig[1, i][1, 2], plt[i])
    end
    ylims!(ax[3], 0, 1.1p.ζi)
    axislegend(ax[3]; position=:rt)
    rowsize!(fig.layout, 2, Relative(1 / 4))
    display(fig)

    anim = VideoStream(fig)
    return (; fig, plt, anim, Vn, iyp)
end

@views function update_visualization!(viz, s)
    Vn, plt, fig, iyp = viz.Vn, viz.plt, viz.fig, viz.iyp
    Vx, Vy, ζ = s.Vx, s.Vy, s.ζ

    @. Vn = sqrt((0.5 * (Vx[1:end-1, :] + Vx[2:end, :]))^2 +
                 (0.5 * (Vy[:, 1:end-1] + Vy[:, 2:end]))^2)
    plt[1][3] = ζ
    plt[2][3] = Vn
    plt[3][2] = ζ[:, iyp]
    display(fig)
    recordframe!(viz.anim)
    return nothing
end
