# Initial conditions for the original circular dam-break experiment
@views function initialize_dam_break!(state, grid, p)
    h, B, ζ = state.h, state.B, state.ζ
    xc, yc = grid.xc, grid.yc
    xs, ys, Bs, σs = p.xs, p.ys, p.Bs, p.σs
    ζi, ζo, R = p.ζi, p.ζo, p.R

    # Gaussian shoal
    @. B = Bs * exp(-((xc - xs)^2 + (yc' - ys)^2) / σs^2)

    # Circular dam break: higher free surface inside the radius R
    @. ζ = ifelse(xc^2 + yc'^2 < R^2, ζi, ζo)
    @. h = ζ - B

    # Velocities and discharges remain zero (water initially at rest)
    return nothing
end

# Initial conditions for lake at rest over the shoal
@views function initialize_lake_at_rest!(state, grid, p)
    h, B, ζ = state.h, state.B, state.ζ
    xc, yc = grid.xc, grid.yc
    xs, ys, Bs, σs = p.xs, p.ys, p.Bs, p.σs
    ζo = p.ζo

    # Gaussian shoal
    @. B = Bs * exp(-((xc - xs)^2 + (yc' - ys)^2) / σs^2)

    # Lake at rest: free surface is constant, water depth varies with bathymetry
    @. ζ = ζo
    @. h = ζ - B

    # Velocities and discharges remain zero (water initially at rest)
    return nothing
end