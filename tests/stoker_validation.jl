# Analytical Stoker solution for a planar dam break on a flat bed.

# When run directly, simulates the naive src/ShallowWater2D.jl solver on a
# 255 x 255 grid to t=8 and prints numerical errors and volume diagnostics:
#   julia --project tests/stoker_validation.jl
# Versioned runners reuse this analytical solution for their quick test and
# --stoker-full (nx=255, t=8), with relative L1 limits of 1% for h and 3% for Vx.


module StokerValidation

using Printf

include(joinpath(@__DIR__, "..", "src", "ShallowWater2D.jl"))
include(joinpath(@__DIR__, "..", "scripts", "initial_conditions.jl"))
using .ShallowWater2D

# Relative L1 and physical-invariant limits for the nx=255, t=8 preset.
const FULL_STOKER_TOLERANCES = (
    relative_l1_h = 1e-2,
    relative_l1_u = 3e-2,
    relative_volume = 1e-10,
    transverse_velocity = 1e-12,
)

# Both arguments contain global CPU arrays, gathered by the selected solver.
# Integrate along x and average over y; relative L1 uses the exact profile norm.
function stoker_errors(numerical, reference, dx)
    dh = abs.(numerical.h .- reference.h)
    du = abs.(numerical.Vx .- reference.Vx)
    ny = size(numerical.h, 2)
    return (; linf_h=maximum(dh), linf_u=maximum(du),
            l1_h=sum(dh) * dx / ny, l1_u=sum(du) * dx / ny,
            relative_l1_h=sum(dh) / sum(abs, reference.h),
            relative_l1_u=sum(du) / sum(abs, reference.Vx))
end

function stoker_residual(hm, p)
    u_rarefaction = 2 * (sqrt(p.g * p.ζi) - sqrt(p.g * hm))
    u_shock = (hm - p.ζo) * sqrt(p.g * (hm + p.ζo) / (2 * hm * p.ζo))
    return u_rarefaction - u_shock
end

function stoker_residual_derivative(hm, p)
    A = sqrt(p.g * (hm + p.ζo) / (2 * hm * p.ζo))
    return -sqrt(p.g / hm) - A +
           (hm - p.ζo) * A * p.ζo / (2 * hm * (hm + p.ζo))
end

function solve_middle_depth(p; tol=1e-12, maxiter=100)
    p.ζo > 0 || error("Stoker's solution requires a wet downstream bed")
    p.ζi > p.ζo || error("The upstream depth must be larger than the downstream depth")

    hm = (p.ζi + p.ζo) / 2

    for _ in 1:maxiter
        residual = stoker_residual(hm, p)
        abs(residual) <= tol && return hm

        derivative = stoker_residual_derivative(hm, p)
        iszero(derivative) && error("Newton iteration reached a zero derivative")

        hm -= residual / derivative
        p.ζo < hm < p.ζi || error("Newton iteration left the physical interval")
    end

    error("Newton iteration did not converge")
end

function fill_stoker_reference!(state, grid, p, hm, t)
    t > 0 || error("The reference solution is defined for t > 0")

    h, B, ζ = state.h, state.B, state.ζ
    Vx, Vy = state.Vx, state.Vy

    cL = sqrt(p.g * p.ζi)
    cm = sqrt(p.g * hm)
    um = 2 * (cL - cm)
    shock_speed = hm * um / (hm - p.ζo)

    for i in axes(h, 1)
        ξ = grid.xc[i] / t

        depth = if ξ <= -cL
            p.ζi
        elseif ξ <= um - cm
            (2 * cL - ξ)^2 / (9 * p.g)
        elseif ξ < shock_speed
            hm
        else
            p.ζo
        end

        h[i, :] .= depth
    end

    xf = range(-p.lx / 2, p.lx / 2; length=p.nx + 1)
    for i in axes(Vx, 1)
        ξ = xf[i] / t

        velocity = if ξ <= -cL
            0.0
        elseif ξ <= um - cm
            (2 / 3) * (ξ + cL)
        elseif ξ < shock_speed
            um
        else
            0.0
        end

        Vx[i, :] .= velocity
    end

    fill!(Vy, 0.0)
    @. ζ = h + B
    return nothing
end

function run_stoker_validation()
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
        ttot = 8.0,
        nx   = 255,
        ny   = 255,
        cfl  = 0.5,
        nvis = 10,
    )

    state, grid = initialize_state(p)
    reference, reference_grid = initialize_state(p)
    initialize_planar_dam_break!(state, grid, p)

    initial_volume = sum(state.h) * grid.dx * grid.dy
    hm = solve_middle_depth(p)
    cm = sqrt(p.g * hm)
    um = 2 * (sqrt(p.g * p.ζi) - cm)
    shock_speed = hm * um / (hm - p.ζo)

    @printf("Stoker state: hm = %.12f, um = %.12f, s = %.12f\n",
            hm, um, shock_speed)

    t = 0.0
    iteration = 0
    max_depth_error = 0.0
    max_velocity_error = 0.0
    max_depth_l1 = 0.0
    max_velocity_l1 = 0.0
    iy = cld(p.ny, 2)

    while t < p.ttot
        iteration += 1
        Δt = compute_timestep(state, p, grid, t)
        step!(state, p, grid, Δt)
        t += Δt

        fill_stoker_reference!(reference, reference_grid, p, hm, t)

        depth_error = maximum(abs, state.h .- reference.h)
        velocity_error = maximum(abs, state.Vx .- reference.Vx)
        depth_l1 = sum(abs, state.h[:, iy] .- reference.h[:, iy]) * grid.dx
        velocity_l1 = sum(abs, state.Vx[:, iy] .- reference.Vx[:, iy]) * grid.dx

        max_depth_error = max(max_depth_error, depth_error)
        max_velocity_error = max(max_velocity_error, velocity_error)
        max_depth_l1 = max(max_depth_l1, depth_l1)
        max_velocity_l1 = max(max_velocity_l1, velocity_l1)

        if iteration % p.nvis == 0 || t >= p.ttot
            volume_error = sum(state.h) * grid.dx * grid.dy / initial_volume - 1
            @printf("it = %d, t = %1.3f, min(h) = %1.3e, volume error = %1.3e, err_h = %1.3e, err_v = %1.3e, L1_h = %1.3e, L1_v = %1.3e\n",
                    iteration, t, minimum(state.h), volume_error,
                    depth_error, velocity_error, depth_l1, velocity_l1)
        end
    end

    @printf("Maximum errors: err_h = %1.3e, err_v = %1.3e, L1_h = %1.3e, L1_v = %1.3e\n",
            max_depth_error, max_velocity_error, max_depth_l1, max_velocity_l1)
    return nothing
end

end # module StokerValidation

if abspath(PROGRAM_FILE) == @__FILE__
    StokerValidation.run_stoker_validation()
end
