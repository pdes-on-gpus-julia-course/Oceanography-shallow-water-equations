# Numerical validation shared by the base and v1 test runners; not a standalone
# entry point. The runner loads its solver and supplies the parsed CLI options.
# Regression cases compare lake rest, planar/circular dam breaks and signed flow
# against the actual src/ShallowWater2D.jl solver at every step. Checks include
# CFL/time agreement, fields, valid halos/corners, shared faces, walls and gather.
# Internal halos are deliberately poisoned before initialization to test repair.
# Requires positive finite minimum depth and relative volume drift below 2e-12.
# A separate Stoker run compares with the analytical solution at t=2, using
# normalized domain-mean depth/velocity error limits of 0.05/0.08.
# Regression defaults: at most 50 steps or t=8; flags can select a grid/step limit.
# No videos or performance measurements are produced. All ranks participate in
# collective checks; root additionally verifies the reconstructed global fields.

using Test
using MPI
using Printf
include(joinpath(@__DIR__, "..", "stoker_validation.jl"))
include(joinpath(@__DIR__, "..", "..", "scripts", "initial_conditions.jl"))
include(joinpath(@__DIR__, "..", "..", "scripts", "parameters.jl"))

# Use the actual naive solver loaded by StokerValidation, not a saved copy.
const SerialReference = StokerValidation.ShallowWater2D
const Solver = ShallowWater2D_xPU_MPI

function local_offsets(grid)
    !grid.use_mpi && return (0, 0)
    return hasproperty(grid, :offset_x) ?
        (grid.offset_x - 1, grid.offset_y - 1) : (0, grid.offset - 1)
end

function check_fields(state, reference, grid)
    ox, oy = local_offsets(grid)
    for name in (:h, :B, :ζ, :Vx, :Vy, :qx, :qy)
        A, R = Array(getproperty(state, name)), getproperty(reference, name)
        ir = max(1, 1-ox):min(size(A, 1), size(R, 1)-ox)
        jr = max(1, 1-oy):min(size(A, 2), size(R, 2)-oy)
        # Includes valid halo cells, MPI corners and shared staggered faces.
        @test isapprox(A[ir, jr], R[ir .+ ox, jr .+ oy]; atol=2e-12, rtol=2e-11)
    end
    if !grid.use_mpi
        for name in keys(reference)
            @test isapprox(Array(getproperty(state, name)), getproperty(reference, name);
                           atol=2e-12, rtol=2e-11)
        end
    end
end

function seed_velocity!(s, p)
    for j in 1:p.ny, i in 2:p.nx
        s.Vx[i, j] = 0.04 * sinpi((i-1)/p.nx) * cospi(2*(j-0.5)/p.ny)
        s.qx[i, j] = max(s.Vx[i, j], 0) * s.h[i-1, j] + min(s.Vx[i, j], 0) * s.h[i, j]
    end
    for j in 2:p.ny, i in 1:p.nx
        s.Vy[i, j] = -0.03 * cospi(2*(i-0.5)/p.nx) * sinpi((j-1)/p.ny)
        s.qy[i, j] = max(s.Vy[i, j], 0) * s.h[i, j-1] + min(s.Vy[i, j], 0) * s.h[i, j]
    end
end

function poison_internal_halos!(state, grid)
    grid.use_mpi || return
    for name in (:h, :Vx, :Vy, :qx, :qy)
        A = getproperty(state, name)
        if hasproperty(grid, :left)
            !grid.left && fill!(view(A, 1:1, :), NaN)
            !grid.right && fill!(view(A, size(A, 1):size(A, 1), :), NaN)
        end
        !grid.bottom && fill!(view(A, :, 1:1), NaN)
        !grid.top && fill!(view(A, :, size(A, 2):size(A, 2)), NaN)
    end
end

function check_integrity(state, grid, initial_volume)
    hmin = minimum_depth(state, grid)
    @test isfinite(hmin) && hmin > 0
    @test abs(Solver.volume(state, grid) / initial_volume - 1) < 2e-12
end

function check_gather(state, reference, grid; lake=false)
    result = gather_state(state, (; nx=size(reference.h, 1), ny=size(reference.h, 2)), grid)
    if grid.me == 0
        for name in keys(result)
            A = getproperty(result, name)
            @test all(isfinite, A)
            @test isapprox(A, getproperty(reference, name); atol=2e-12, rtol=2e-11)
        end
        @test all(iszero, result.Vx[[1, end], :])
        @test all(iszero, result.Vy[:, [1, end]])
        @test all(iszero, result.qx[[1, end], :])
        @test all(iszero, result.qy[:, [1, end]])
        if lake
            @test maximum(abs, result.Vx) < 2e-12
            @test maximum(abs, result.Vy) < 2e-12
            @test maximum(result.ζ) - minimum(result.ζ) < 2e-12
        end
    end
end

function initialize_test_state(p, options)
    if isnothing(options.boundary_width)
        return initialize_state(p; use_mpi=options.mpi, hide_communication=options.hide)
    end
    return initialize_state(p; use_mpi=options.mpi, hide_communication=options.hide,
                            boundary_width=options.boundary_width)
end

function regression_checks(p, options)
    state, grid = initialize_test_state(p, options)
    try
        for (initial!, moving) in ((initialize_lake_at_rest!, false),
                (initialize_circular_dam_break!, false),
                (initialize_planar_dam_break!, false),
                (initialize_circular_dam_break!, true))
            foreach(A -> fill!(A, 0), state)
            reference, rg = SerialReference.initialize_state(p)
            initial!(reference, rg, p)
            initial!(state, grid, p)
            if moving
                seed_velocity!(reference, p)
                ox, oy = local_offsets(grid)
                for name in (:Vx, :Vy, :qx, :qy)
                    A, R = getproperty(state, name), getproperty(reference, name)
                    copyto!(A, [R[clamp(i+ox, 1, size(R, 1)), clamp(j+oy, 1, size(R, 2))]
                        for i in axes(A, 1), j in axes(A, 2)])
                end
            end
            poison_internal_halos!(state, grid)
            initialize_halos!(state, grid)
            check_fields(state, reference, grid)
            v0 = Solver.volume(state, grid)
            h0 = copy(reference.h)
            t, tref = 0.0, 0.0
            for it in 1:options.steps
                dt = compute_timestep(state, p, grid, t)
                refdt = SerialReference.compute_timestep(reference, p, rg, tref)
                @test isapprox(dt, refdt; atol=2e-14, rtol=2e-12)
                SerialReference.step!(reference, p, rg, refdt)
                step!(state, p, grid, dt)
                t += dt
                tref += refdt
                @test isapprox(t, tref; atol=2e-14, rtol=2e-12)
                check_fields(state, reference, grid)
                check_integrity(state, grid, v0)
                t >= p.ttot && break
            end
            lake = initial! === initialize_lake_at_rest!
            lake && @test maximum(abs, reference.h .- h0) < 2e-12
            check_gather(state, reference, grid; lake)
        end
    finally
        finalize_grid(grid; finalize_mpi=false)
    end
end

function stoker_check(options; nprocs)
    # At t=2 waves are far from the walls. Even nx puts the dam between cells;
    # ny fits both slab and 2D layouts, including communication hiding.
    by = isnothing(options.boundary_width) ? 2 : options.boundary_width[2]
    ny = max(4, 2by) * nprocs
    p = merge(default_parameters(; ttot=2.0), (; nx=128, ny, Bs=0.0))
    state, grid = initialize_test_state(p, options)
    try
        initialize_planar_dam_break!(state, grid, p)
        initialize_halos!(state, grid)
        v0 = Solver.volume(state, grid)
        t = 0.0
        while t < p.ttot
            dt = compute_timestep(state, p, grid, t)
            @test isfinite(dt) && 0 < dt <= p.ttot - t
            step!(state, p, grid, dt)
            t += dt
            check_integrity(state, grid, v0)
        end
        result = gather_state(state, p, grid)
        if grid.me == 0
            reference, rg = SerialReference.initialize_state(p)
            hm = StokerValidation.solve_middle_depth(p)
            StokerValidation.fill_stoker_reference!(reference, rg, p, hm, t)
            um = 2 * (sqrt(p.g * p.ζi) - sqrt(p.g * hm))
            # Domain-mean absolute errors normalized by the depth jump and
            # plateau velocity. Allow first-order smearing at the shock.
            eh = sum(abs, result.h .- reference.h) / length(result.h) / (p.ζi-p.ζo)
            eu = sum(abs, result.Vx .- reference.Vx) / length(result.Vx) / um
            @test eh < 0.05
            @test eu < 0.08
            @test maximum(abs, result.Vy) < 2e-12
            @printf("Stoker normalized mean errors: h=%.4e, Vx=%.4e\n", eh, eu)
        end
    finally
        finalize_grid(grid; finalize_mpi=false)
    end
end

function run_validation(; version, two_dimensional, options)
    use_mpi = options.mpi
    owns_mpi = use_mpi && !MPI.Initialized()
    owns_mpi && MPI.Init()
    nprocs = use_mpi ? MPI.Comm_size(MPI.COMM_WORLD) : 1
    try
        @testset "$version: lake, conservation, halos and serial equivalence" begin
            if two_dimensional
                px, py = use_mpi ? MPI.Dims_create(nprocs, (0, 0)) : (1, 1)
                sizes = ((8px, 10py), (8px+1, 10py+1), (4px, 4py))
            else
                sizes = ((31, 12nprocs),)
            end
            if !isnothing(options.nx) || !isnothing(options.ny)
                nx, ny = first(sizes)
                sizes = ((something(options.nx, nx), something(options.ny, ny)),)
            end
            for (nx, ny) in sizes
                @testset "grid $(nx)x$(ny)" begin
                    p = merge(default_parameters(; ttot=8.0), (; nx, ny, Bs=0.25))
                    regression_checks(p, options)
                end
            end
        end
        @testset "$version: analytical Stoker solution" begin
            stoker_check(options; nprocs)
        end
    finally
        owns_mpi && MPI.Finalize()
    end
end
