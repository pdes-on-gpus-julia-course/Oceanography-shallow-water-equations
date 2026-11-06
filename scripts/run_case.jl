using Printf

include(joinpath(@__DIR__, "..", "src", "ShallowWater2D.jl"))
include(joinpath(@__DIR__, "initial_conditions.jl"))
include(joinpath(@__DIR__, "visualize.jl"))
using .ShallowWater2D

function default_parameters(; ttot=20.0)
    return (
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
        ttot = ttot,
        nx   = 255,
        ny   = 255,
        cfl  = 0.5,
        nvis = 10,
    )
end

function run_case(initial_condition!; p=default_parameters(), output)
    state, grid = initialize_state(p)
    initial_condition!(state, grid, p)

    initial_volume = sum(state.h) * grid.dx * grid.dy
    video = start_recording(state, p, grid)

    t = 0.0
    iteration = 0

    while t < p.ttot
        iteration += 1
        Δt = compute_timestep(state, p, grid, t)
        step!(state, p, grid, Δt)
        t += Δt

        if iteration % p.nvis == 0 || t >= p.ttot
            volume_error = sum(state.h) * grid.dx * grid.dy / initial_volume - 1
            @printf("it = %d, t = %1.3f, min(h) = %1.3e, volume error = %1.3e\n",
                    iteration, t, minimum(state.h), volume_error)
            record_frame!(video, state)
        end
    end

    output_path = joinpath(@__DIR__, "..", "videos", output)
    mkpath(dirname(output_path))
    save(output_path, video.anim)
    println("Video saved to $output_path")
    return nothing
end
