using Printf
using Test

# Use --verbose to print the results every nvis iterations.
include(joinpath(@__DIR__, "..", "src", "ShallowWater2D_xPU.jl"))
using .ShallowWater2D

# These limits are for the default case, with nx=255 and ttot=8.
const STOKER_TOLERANCES = (
    relative_l1_h = 1e-2,
    relative_l1_u = 3e-2,
    relative_volume = 1e-10,
    transverse_velocity = 1e-12,
)

function stoker_parameters()
    return (lx=20.0, ly=20.0, g=1.0, ζi=1.0, ζo=0.5,
            ttot=8.0, nx=255, ny=255, cfl=0.5, nvis=10)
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
    if p.ζo <= 0
        error("Stoker's solution requires a wet downstream bed")
    end
    if p.ζi <= p.ζo
        error("The upstream depth must be larger than the downstream depth")
    end
    hm = (p.ζi + p.ζo) / 2
    for _ in 1:maxiter
        residual = stoker_residual(hm, p)
        if abs(residual) <= tol
            return hm
        end
        derivative = stoker_residual_derivative(hm, p)
        if derivative == 0
            error("Newton iteration reached a zero derivative")
        end
        hm -= residual / derivative
        if !(p.ζo < hm < p.ζi)
            error("Newton iteration left the physical interval")
        end
    end
    error("Newton iteration did not converge")
end

# Compute the exact solution on the CPU.
function fill_stoker_reference!(reference, grid, p, hm, t)
    if t <= 0
        error("The reference solution is defined for t > 0")
    end
    cL = sqrt(p.g * p.ζi)
    cm = sqrt(p.g * hm)
    um = 2 * (cL - cm)
    shock_speed = hm * um / (hm - p.ζo)
    for i in eachindex(reference.h)
        ξ = grid.xc[i] / t
        if ξ <= -cL
            reference.h[i] = p.ζi
        elseif ξ <= um - cm
            reference.h[i] = (2 * cL - ξ)^2 / (9 * p.g)
        elseif ξ < shock_speed
            reference.h[i] = hm
        else
            reference.h[i] = p.ζo
        end
    end
    xf = range(-p.lx / 2, p.lx / 2; length=p.nx + 1)
    for i in eachindex(reference.Vx)
        ξ = xf[i] / t
        if ξ <= -cL
            reference.Vx[i] = 0.0
        elseif ξ <= um - cm
            reference.Vx[i] = (2 / 3) * (ξ + cL)
        elseif ξ < shock_speed
            reference.Vx[i] = um
        else
            reference.Vx[i] = 0.0
        end
    end
    return nothing
end

# Copy the numerical solution to CPU arrays, also when the solver uses CUDA.
function copy_snapshot!(host, state)
    copyto!(host.h, state.h)
    copyto!(host.ζ, state.ζ)
    copyto!(host.Vx, state.Vx)
    copyto!(host.Vy, state.Vy)
    copyto!(host.qx, state.qx)
    copyto!(host.qy, state.qy)
    return nothing
end

function stoker_errors(host, reference, grid)
    # Check every section along y, since the exact solution only depends on x.
    ny = size(host.h, 2)
    error_h = 0.0
    error_u = 0.0
    linf_h = 0.0
    linf_u = 0.0

    for j in 1:ny
        for i in 1:length(reference.h)
            difference = abs(host.h[i, j] - reference.h[i])
            error_h += difference
            linf_h = max(linf_h, difference)
        end
        for i in 1:length(reference.Vx)
            difference = abs(host.Vx[i, j] - reference.Vx[i])
            error_u += difference
            linf_u = max(linf_u, difference)
        end
    end

    l1_h = error_h * grid.dx / ny
    l1_u = error_u * grid.dx / ny
    relative_l1_h = error_h / (ny * sum(abs, reference.h))
    relative_l1_u = error_u / (ny * sum(abs, reference.Vx))

    return (
        linf_h=linf_h, linf_u=linf_u,
        l1_h=l1_h, l1_u=l1_u,
        relative_l1_h=relative_l1_h, relative_l1_u=relative_l1_u,
    )
end


function run_stoker_validation(;
    p=stoker_parameters(), tolerances=STOKER_TOLERANCES, verbose=false
)
    if ShallowWater2D.USE_GPU
        backend = "CUDA GPU"
    else
        backend = "Threads CPU"
    end
    result = nothing
    println("Stoker validation | backend=$backend | grid=$(p.nx)x$(p.ny) | Float64")
    println("Final relative L1 limits: h=$(tolerances.relative_l1_h), u=$(tolerances.relative_l1_u)")

    @testset "Stoker validation ($backend)" begin
        if !(p.g > 0 && p.lx > 0 && p.ly > 0)
            error("g, lx and ly must be positive")
        end
        if !(p.nx >= 2 && p.ny >= 2)
            error("nx and ny must be at least 2")
        end
        if !(p.ttot > 0 && isfinite(p.ttot))
            error("ttot must be finite and positive")
        end
        if !(0 < p.cfl <= 0.5)
            error("Use 0 < cfl <= 0.5 for this validation")
        end
        if p.nvis <= 0
            error("nvis must be positive")
        end
        for tolerance in values(tolerances)
            if !isfinite(tolerance) || tolerance < 0
                error("Tolerances must be finite and nonnegative")
            end
        end

        if ShallowWater2D.USE_GPU
            cuda = ShallowWater2D.CUDA
            if !cuda.functional()
                error("USE_GPU=true but CUDA is not functional")
            end
            cuda.allowscalar(false)
        end
        state, grid = initialize_state(p)
        @test eltype(state.h) === Float64
        for field in values(state)
            if ShallowWater2D.USE_GPU
                @test field isa ShallowWater2D.CUDA.CuArray
            else
                @test field isa Array
            end
        end

        hm = solve_middle_depth(p)
        cm = sqrt(p.g * hm)
        um = 2 * (sqrt(p.g * p.ζi) - cm)
        shock_speed = hm * um / (hm - p.ζo)

        # The exact solution is valid until the waves reach the boundaries.
        boundary_time = min(p.lx / (2 * sqrt(p.g * p.ζi)), p.lx / (2 * shock_speed))
        if p.ttot >= boundary_time
            error("ttot must be below boundary-arrival time $boundary_time")
        end
        @test abs(stoker_residual(hm, p)) <= 1e-12

        # Initialize on CPU and transfer once.
        depth = zeros(p.nx, p.ny)
        for j in 1:p.ny
            for i in 1:p.nx
                if grid.xc[i] < 0
                    depth[i, j] = p.ζi
                else
                    depth[i, j] = p.ζo
                end
            end
        end
        fill!(state.B, 0.0)
        copyto!(state.h, depth)
        copyto!(state.ζ, depth)
        host = (
            h=Array(state.h), ζ=Array(state.ζ),
            Vx=Array(state.Vx), Vy=Array(state.Vy),
            qx=Array(state.qx), qy=Array(state.qy),
        )
        reference = (h=zeros(p.nx), Vx=zeros(p.nx + 1))
        initial_volume = sum(host.h) * grid.dx * grid.dy
        @test initial_volume > 0
        @printf("Exact state: hm=%.12f, um=%.12f, shock speed=%.12f\n", hm, um, shock_speed)

        t = 0.0
        iteration = 0
        min_depth = minimum(host.h)
        max_volume_error = 0.0
        max_transverse_velocity = 0.0
        all_finite = true

        while t < p.ttot
            dt = compute_timestep(state, p, grid, t)
            if !isfinite(dt) || dt <= 0 || t + dt <= t
                error("Invalid timestep $dt at t=$t")
            end
            step!(state, p, grid, dt)
            t += dt
            iteration += 1
            copy_snapshot!(host, state)
            for field in values(host)
                if !all(isfinite, field)
                    all_finite = false
                end
            end
            if !all_finite
                error("Non-finite state at iteration $iteration, t=$t")
            end
            min_depth = min(min_depth, minimum(host.h))
            if min_depth <= 0
                error("Non-positive depth at iteration $iteration, t=$t")
            end
            volume_error = abs(sum(host.h) * grid.dx * grid.dy / initial_volume - 1)
            max_volume_error = max(max_volume_error, volume_error)
            max_transverse_velocity = max(max_transverse_velocity, maximum(abs, host.Vy))

            if verbose && (iteration % p.nvis == 0 || t >= p.ttot)
                fill_stoker_reference!(reference, grid, p, hm, t)
                errors = stoker_errors(host, reference, grid)
                @printf("it=%d t=%.3f min(h)=%.3e volume_rel=%.3e Linf_h=%.3e Linf_u=%.3e L1rel_h=%.3e L1rel_u=%.3e\n",
                        iteration, t, minimum(host.h), volume_error,
                        errors.linf_h, errors.linf_u, errors.relative_l1_h, errors.relative_l1_u)
            end
        end

        fill_stoker_reference!(reference, grid, p, hm, t)
        errors = stoker_errors(host, reference, grid)
        @testset "Physical invariants over all iterations" begin
            @test all_finite
            @test min_depth > 0
            @test max_volume_error <= tolerances.relative_volume
            @test max_transverse_velocity <= tolerances.transverse_velocity
            @test t ≈ p.ttot
        end
        @testset "Analytic accuracy at final time" begin
            @test isfinite(errors.relative_l1_h)
            @test isfinite(errors.relative_l1_u)
            @test errors.relative_l1_h <= tolerances.relative_l1_h
            @test errors.relative_l1_u <= tolerances.relative_l1_u
        end
        @printf("FINAL t=%.3f | L1rel_h=%.4f%% (limit %.2f%%), L1rel_u=%.4f%% (limit %.2f%%)\n",
                t, 100 * errors.relative_l1_h, 100 * tolerances.relative_l1_h,
                100 * errors.relative_l1_u, 100 * tolerances.relative_l1_u)
        @printf("DIAGNOSTIC Linf_h=%.3e Linf_u=%.3e L1_h=%.3e L1_u=%.3e\n",
                errors.linf_h, errors.linf_u, errors.l1_h, errors.l1_u)
        @printf("MAX invariants: volume_rel=%.3e, |Vy|=%.3e; min(h)=%.3e\n",
                max_volume_error, max_transverse_velocity, min_depth)
        result = (
            backend=backend, t=t, iteration=iteration, errors=errors,
            min_depth=min_depth, max_volume_error=max_volume_error,
            max_transverse_velocity=max_transverse_velocity,
        )
    end
    # If a test fails, Julia throws an error before reaching this line.
    println("PASS: Stoker validation ($backend)")
    return result
end

if abspath(PROGRAM_FILE) == @__FILE__
    try
        for arg in ARGS
            if arg != "--verbose" && arg != "-verbose" && arg != "-v"
                error("Usage: julia tests/stoker_validation_xPU.jl [--verbose|-verbose|-v]")
            end
        end
        verbose = "--verbose" in ARGS || "-verbose" in ARGS || "-v" in ARGS
        run_stoker_validation(; verbose=verbose)
    catch
        println(stderr, "FAIL: Stoker validation; see test failures or error details.")
        rethrow()
    end
end
