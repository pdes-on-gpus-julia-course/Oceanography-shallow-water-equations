using CairoMakie
using Printf

@views function start_recording(state, p, grid)
    xc, yc = grid.xc, grid.yc
    ζ, B = state.ζ, state.B
    section_index = clamp(round(Int, (p.ys + p.ly / 2) / grid.dy + 0.5), 1, p.ny)
    speed = zeros(p.nx, p.ny)

    fig = Figure(size=(1000, 650))
    ax = (Axis(fig[1, 1][1, 1]; aspect=DataAspect(), title="ζ"),
          Axis(fig[1, 2][1, 1]; aspect=DataAspect(), title="|V|"),
          Axis(fig[2, 1:2]; title=@sprintf("y = %1.2f", yc[section_index]), xlabel="x"))

    surface_plot = heatmap!(ax[1], xc, yc, ζ; colormap=:ice,
                            colorrange=(p.ζo - 0.1, p.ζi + 0.1))
    speed_plot = heatmap!(ax[2], xc, yc, speed; colormap=:inferno,
                          colorrange=(0, 0.5))
    section_plot = lines!(ax[3], xc, ζ[:, section_index]; label="ζ")
    lines!(ax[3], xc, B[:, section_index]; color=:black, label="B")

    if minimum(B) < p.Bs / 2 < maximum(B)
        for axis in ax[1:2]
            contour!(axis, xc, yc, B; levels=[p.Bs / 2],
                     color=:white, linestyle=:dash)
        end
    end

    Colorbar(fig[1, 1][1, 2], surface_plot)
    Colorbar(fig[1, 2][1, 2], speed_plot)
    ylims!(ax[3], 0, 1.1p.ζi)
    axislegend(ax[3]; position=:rt)
    rowsize!(fig.layout, 2, Relative(1 / 4))

    anim = VideoStream(fig)
    return (; anim, surface_plot, speed_plot, section_plot, speed, section_index)
end

@views function record_frame!(video, state)
    Vx, Vy, ζ = state.Vx, state.Vy, state.ζ

    @. video.speed = sqrt((0.5 * (Vx[1:end-1, :] + Vx[2:end, :]))^2 +
                          (0.5 * (Vy[:, 1:end-1] + Vy[:, 2:end]))^2)
    video.surface_plot[3] = ζ
    video.speed_plot[3] = video.speed
    video.section_plot[2] = ζ[:, video.section_index]
    recordframe!(video.anim)
    return nothing
end
