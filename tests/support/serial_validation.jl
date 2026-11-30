using Test
include(joinpath(@__DIR__, "..", "stoker_validation.jl"))
using .StokerValidation.ShallowWater2D
include(joinpath(TEST_ROOT, "scripts", "parameters.jl"))
include(joinpath(TEST_ROOT, "scripts", "initial_conditions.jl"))

function check_serial_integrity(state, grid, v0; volume_tolerance=2e-12)
    @test all(A -> all(isfinite, A), values(state))
    @test minimum(state.h) > 0
    @test abs(sum(state.h) * grid.dx * grid.dy / v0 - 1) < volume_tolerance
    @test all(iszero, state.Vx[[1, end], :])
    @test all(iszero, state.Vy[:, [1, end]])
    @test all(iszero, state.qx[[1, end], :])
    @test all(iszero, state.qy[:, [1, end]])
end

@testset "Serial: lake, dam breaks, conservation and walls" begin
    p = merge(default_parameters(; ttot=8.0),
              (; nx=something(options.nx, 31), ny=something(options.ny, 24), Bs=0.25))
    for initial! in (initialize_lake_at_rest!, initialize_circular_dam_break!, initialize_planar_dam_break!)
        state, grid = initialize_state(p)
        initial!(state, grid, p)
        h0 = copy(state.h)
        v0 = sum(state.h) * grid.dx * grid.dy
        t = 0.0
        for _ in 1:options.steps
            dt = compute_timestep(state, p, grid, t)
            @test isfinite(dt) && 0 < dt <= p.ttot - t && t + dt > t
            step!(state, p, grid, dt)
            t += dt
            check_serial_integrity(state, grid, v0)
            t >= p.ttot && break
        end
        if initial! === initialize_lake_at_rest!
            @test maximum(abs, state.h .- h0) < 2e-12
            @test maximum(abs, state.Vx) < 2e-12
            @test maximum(abs, state.Vy) < 2e-12
        end
    end
end

@testset "Serial: analytical Stoker solution" begin
    p = merge(default_parameters(; ttot=options.stoker_full ? 8.0 : 2.0),
              (; nx=options.stoker_full ? 255 : 128, ny=options.stoker_full ? 255 : 4, Bs=0.0))
    state, grid = initialize_state(p)
    reference, rg = initialize_state(p)
    initialize_planar_dam_break!(state, grid, p)
    v0 = sum(state.h) * grid.dx * grid.dy
    hm = StokerValidation.solve_middle_depth(p)
    @test abs(StokerValidation.stoker_residual(hm, p)) <= 1e-12
    um = 2 * (sqrt(p.g * p.ζi) - sqrt(p.g * hm))
    shock_speed = hm * um / (hm - p.ζo)
    @test p.ttot < min(p.lx / (2sqrt(p.g * p.ζi)), p.lx / (2shock_speed))
    tol = StokerValidation.FULL_STOKER_TOLERANCES
    t, iteration = 0.0, 0
    while t < p.ttot
        dt = compute_timestep(state, p, grid, t)
        @test isfinite(dt) && 0 < dt <= p.ttot - t && t + dt > t
        step!(state, p, grid, dt)
        t += dt
        iteration += 1
        check_serial_integrity(state, grid, v0;
            volume_tolerance=options.stoker_full ? tol.relative_volume : 2e-12)
        @test maximum(abs, state.Vy) <= tol.transverse_velocity
        options.verbose && iteration % p.nvis == 0 && println("Serial Stoker: iteration=$iteration t=$t")
    end
    @test t ≈ p.ttot
    StokerValidation.fill_stoker_reference!(reference, rg, p, hm, t)
    if options.stoker_full
        errors = StokerValidation.stoker_errors(state, reference, grid.dx)
        @test errors.relative_l1_h <= tol.relative_l1_h
        @test errors.relative_l1_u <= tol.relative_l1_u
        println("Serial Stoker full: ", errors)
    else
        eh = sum(abs, state.h .- reference.h) / length(state.h) / (p.ζi - p.ζo)
        eu = sum(abs, state.Vx .- reference.Vx) / length(state.Vx) / um
        @test eh < 0.05
        @test eu < 0.08
        println("Serial Stoker quick: h=$eh Vx=$eu")
    end
end
