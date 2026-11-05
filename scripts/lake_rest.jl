using Printf

include(joinpath(@__DIR__, "..", "src", "ShallowWater2D.jl"))
include(joinpath(@__DIR__, "initial_conditions.jl"))
include(joinpath(@__DIR__, "visualize.jl"))
using .ShallowWater2D

function shallow_water_2d()
    # Physical and numerical parameters (same values as in the original template)
    p = (
        lx   = 20.0,
        ly   = 20.0,
        g    = 1.0,
        ζi   = 1.0,
        ζo   = 0.5,
        R    = 2.5,
        Bs   = 0.5,
        σs   = 2.0,
        xs   = 5.0,
        ys   = 0.0,
        ttot = 20.0,
        nx   = 255,
        ny   = 255,
        cfl  = 0.5,
        nvis = 10,
    )

    # Allocate arrays and grid, then set the experiment's initial conditions
    state, grid = initialize_state(p)
    initialize_lake_at_rest!(state, grid, p)
    vol0 = sum(state.h) * grid.dx * grid.dy

    # Original plots and animation
    viz = initialize_visualization(state, p, grid)

    # Original time loop
    t = 0.0
    it = 0
    while t < p.ttot
        it += 1
        Δt = compute_timestep(state, p, grid, t)
        step!(state, p, grid, Δt)
        t += Δt

        if it % p.nvis == 0 || t >= p.ttot
            @printf("it = %d, t = %1.3f, min(h) = %1.3e, volume error = %1.3e\n",
                    it, t, minimum(state.h),
                    sum(state.h) * grid.dx * grid.dy / vol0 - 1)
            update_visualization!(viz, state)
        end
    end

    save("shallow_water_2d.mp4", viz.anim)
    return nothing
end

shallow_water_2d()
