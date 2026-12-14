# # A planar dam break in Julia
#
# A straight dam separates water at depths 1 and 0.5. Removing it produces
# a rarefaction on the deep side and a bore on the shallow side. This example
# advances the serial solver on 64 × 32 cells until model time 1, before either
# wave reaches a wall. The same update is used in the Stoker refinement study.

root = dirname(dirname(Base.active_project()))
include(joinpath(root, "src", "ShallowWater2D.jl"))
include(joinpath(root, "scripts", "parameters.jl"))
include(joinpath(root, "scripts", "initial_conditions.jl"))
using .ShallowWater2D

# Depth is stored at cell centres and discharge on cell faces. At the walls
# the normal discharge vanishes, so the total volume should stay constant.

p = merge(default_parameters(; ttot=1.0), (; nx=64, ny=32))
state, grid = initialize_state(p)
initialize_planar_dam_break!(state, grid, p)
volume() = sum(state.h) * grid.dx * grid.dy
initial_volume = volume()

# Recompute the CFL step as the wave accelerates. The last step lands at
# the requested time. Each step moves water between neighbouring cells.

function advance!(state, p, grid)
    t = 0.0
    while t < p.ttot
        dt = compute_timestep(state, p, grid, t)
        step!(state, p, grid, dt)
        t += dt
    end
    return t
end

t = advance!(state, p, grid)
drift = abs(volume() / initial_volume - 1)
@assert t == p.ttot && drift < 1e-12
@assert minimum(state.h) > 0 && maximum(state.Vx) > 0
println("Final time = ", t, ", relative volume drift = ", drift)

# Volume conservation tests the flux update. The depth and velocity errors in
# the [course presentation](Oceanography.pdf) also measure where the wave goes
# and how closely its profile matches the analytical solution.
