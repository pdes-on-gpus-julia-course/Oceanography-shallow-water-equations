@views function initialize_circular_dam_break!(state, grid, p)
    h, B, ζ = state.h, state.B, state.ζ
    xc, yc = grid.xc, grid.yc
    xs, ys, Bs, σs = p.xs, p.ys, p.Bs, p.σs
    ζi, ζo, R = p.ζi, p.ζo, p.R

    @. B = Bs * exp(-((xc - xs)^2 + (yc' - ys)^2) / σs^2)
    @. ζ = ifelse(xc^2 + yc'^2 < R^2, ζi, ζo)
    @. h = ζ - B
    return nothing
end

@views function initialize_lake_at_rest!(state, grid, p)
    h, B, ζ = state.h, state.B, state.ζ
    xc, yc = grid.xc, grid.yc
    xs, ys, Bs, σs = p.xs, p.ys, p.Bs, p.σs
    ζo = p.ζo

    @. B = Bs * exp(-((xc - xs)^2 + (yc' - ys)^2) / σs^2)
    @. ζ = ζo
    @. h = ζ - B
    return nothing
end

@views function initialize_planar_dam_break!(state, grid, p)
    h, B, ζ = state.h, state.B, state.ζ
    xc = grid.xc
    ζi, ζo = p.ζi, p.ζo

    @. B = 0
    @. ζ = ifelse(xc < 0, ζi, ζo)
    @. h = ζ - B
    return nothing
end
