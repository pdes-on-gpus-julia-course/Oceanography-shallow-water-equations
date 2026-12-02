using Printf

include(joinpath(@__DIR__, "..", "src", "ShallowWater2D_xPU_MPI.jl"))
include(joinpath(@__DIR__, "initial_conditions.jl"))
include(joinpath(@__DIR__, "visualize.jl"))
using .ShallowWater2D_xPU_MPI

include(joinpath(@__DIR__, "parameters.jl"))

function run_case(initial_condition!; p=default_parameters(), output,
                  use_mpi=parse(Bool, get(ENV, "USE_MPI", "false")),
                  hide_communication=parse(Bool, get(ENV, "HIDE_COMMUNICATION", "false")),
                  do_visu=parse(Bool, get(ENV, "DO_VISU", "true")))
    # Optional grid overrides also keep the original case entry points useful for MPI.
    p = merge(p, (nx=parse(Int, get(ENV, "NX", string(p.nx))),
                  ny=parse(Int, get(ENV, "NY", string(p.ny)))))
    state, grid = initialize_state(p; use_mpi, hide_communication)
    try
        initial_condition!(state, grid, p)
        initialize_halos!(state, grid)
        initial_volume = ShallowWater2D_xPU_MPI.volume(state, grid)
        snapshot = do_visu ? gather_state(state, p, grid; fields=(:B, :ζ)) : nothing
        plot_grid = (; grid.dx, grid.dy, grid.xc,
                     yc=LinRange(-p.ly/2+grid.dy/2, p.ly/2-grid.dy/2, p.ny))
        video = do_visu && grid.me == 0 ? start_recording(snapshot, p, plot_grid) : nothing
        t = 0.0
        iteration = 0
        while t < p.ttot
            iteration += 1
            Δt = compute_timestep(state, p, grid, t)
            step!(state, p, grid, Δt)
            t += Δt
            if iteration % p.nvis == 0 || t >= p.ttot
                volume_error = ShallowWater2D_xPU_MPI.volume(state, grid) / initial_volume - 1
                hmin = minimum_depth(state, grid)
                if grid.me == 0
                    @printf("it = %d, t = %1.3f, min(h) = %1.3e, volume error = %1.3e\n",
                            iteration, t, hmin, volume_error)
                end
                if do_visu
                    snapshot = gather_state(state, p, grid; fields=(:ζ, :Vx, :Vy))
                    if grid.me == 0
                        record_frame!(video, snapshot)
                    end
                end
            end
        end
        if do_visu && grid.me == 0
            output_path = joinpath(@__DIR__, "..", "videos", output)
            mkpath(dirname(output_path))
            save(output_path, video.anim)
            println("Video saved to $output_path")
        end
        if grid.use_mpi
            # All ranks return only after the root has finished writing output.
            ShallowWater2D_xPU_MPI.MPI.Barrier(grid.comm)
        end
    finally
        finalize_grid(grid)
    end
    return nothing
end
