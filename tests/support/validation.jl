# Numerical validation shared by xPU, xPU_v1, CPU_v2, GPU_v2 and optional xPU_v2.

# Regression cases compare lake rest, planar/circular dam breaks and signed flow
# against the actual src/ShallowWater2D.jl solver at every step. Checks include
# CFL/time agreement, fields, valid halos/corners, shared faces, walls and gather.
# Internal halos are deliberately poisoned before initialization to test repair.

# With communication hiding enabled, the signed-flow case also checks that the
# real splitter prepares all flux send values before the interior is computed.
# Regression/quick checks require positive finite depth and volume drift below 2e-12.

# A separate Stoker run compares with the analytical solution at t=2, using
# normalized domain-mean depth/velocity error limits of 0.05/0.08.

# --stoker-full instead uses nx=255 and t=8, with exact-norm relative L1 limits
# 0.01/0.03, volume drift below 1e-10 and per-step finite/transverse-velocity checks.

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

# Exercise the actual splitter and kernel on the selected CPU/GPU backend.
# NaNs prevent stale or never-written send values from passing the check.
function check_flux_boundaries(state, grid)
    ranges = Solver.flux_ranges(state)
    splitter = Solver.ParallelStencil.ParallelKernel
    outer = splitter.get_ranges_outer(grid.boundary_width, ranges)
    inner = splitter.get_ranges_inner(grid.boundary_width, ranges)
    full_x, full_y = similar(state.qx), similar(state.qy)
    part_x, part_y = similar(state.qx), similar(state.qy)
    foreach(A -> fill!(A, NaN), (full_x, full_y, part_x, part_y))

    Solver.launch_fluxes!(full_x, full_y, state, grid, ranges)
    for boundary in outer
        Solver.launch_fluxes!(part_x, part_y, state, grid, boundary)
    end

    rx, ry, px, py = Array(full_x), Array(full_y), Array(part_x), Array(part_y)
    nx, ny = size(state.h)
    ready(A, R, ir, jr) = all(isfinite, R[ir, jr]) && A[ir, jr] == R[ir, jr]
    # Cell-aligned fields send index 2; normal faces (overlap 3) send index 3.
    @test ready(px, rx, 2:nx, [2, ny-1])
    ir = hasproperty(grid, :ilo) ? (grid.ilo:grid.ihi) : (1:nx)
    @test ready(py, ry, ir, [3, ny-1])
    if hasproperty(grid, :ilo)  # v1 also exchanges along x.
        @test ready(px, rx, [3, nx-1], grid.jlo:grid.jhi)
        @test ready(py, ry, [2, nx-1], 2:ny)
    end

    for interior in inner
        Solver.launch_fluxes!(part_x, part_y, state, grid, interior)
    end
    # Entries outside the kernel's writes remain NaN in both buffers.
    @test isequal(Array(part_x), rx)
    @test isequal(Array(part_y), ry)
end

function local_offsets(grid)
    !grid.use_mpi && return (0, 0)
    return hasproperty(grid, :offset_x) ?
        (grid.offset_x - 1, grid.offset_y - 1) : (0, grid.offset - 1)
end

function check_fields(state, reference, grid; compare_workspace=true)
    ox, oy = local_offsets(grid)
    for name in (:h, :B, :ζ, :Vx, :Vy, :qx, :qy)
        A, R = Array(getproperty(state, name)), getproperty(reference, name)
        ir = max(1, 1-ox):min(size(A, 1), size(R, 1)-ox)
        jr = max(1, 1-oy):min(size(A, 2), size(R, 2)-oy)
        # Includes valid halo cells, MPI corners and shared staggered faces.
        @test isapprox(A[ir, jr], R[ir .+ ox, jr .+ oy]; atol=2e-12, rtol=2e-11)
    end
    # Workspace layout is an implementation detail: optimized versions can
    # remove buffers or fill only the entries consumed by their kernels.
    # The physical-field comparison above always runs, including without MPI.
    if !grid.use_mpi && compare_workspace
        expected = nameof(Solver) == :ShallowWater2D_GPU_MPI ?
            filter(n -> n ∉ (:hx, :hy), keys(reference)) : keys(reference)
        for name in expected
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

function check_integrity(state, grid, initial_volume; volume_tolerance=2e-12)
    hmin = minimum_depth(state, grid)
    volume_error = abs(Solver.volume(state, grid) / initial_volume - 1)
    @test isfinite(hmin) && hmin > 0
    @test volume_error < volume_tolerance
    return (; hmin, volume_error)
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

function regression_checks(p, options; compare_workspace=true)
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
            # Signed flow exercises both upwind directions. Use copies, so this
            # check does not alter the simulation or its serial reference.
            if options.hide && moving
                @testset "Flux boundary-first ordering" begin
                    check_flux_boundaries(state, grid)
                end
            end
            check_fields(state, reference, grid; compare_workspace)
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
                check_fields(state, reference, grid; compare_workspace)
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

function stoker_finite_and_transverse(state, grid)
    ilo = hasproperty(grid, :ilo) ? grid.ilo : 1
    ihi = hasproperty(grid, :ihi) ? grid.ihi : size(state.h, 1)
    finite, transverse = true, 0.0
    for name in (:h, :ζ, :Vx, :Vy, :qx, :qy)
        A = getproperty(state, name)
        ir = ilo:ihi + (name in (:Vx, :qx))
        jr = grid.jlo:grid.jhi + (name in (:Vy, :qy))
        host = Array(view(A, ir, jr))
        finite &= all(isfinite, host)
        name == :Vy && (transverse = maximum(abs, host))
    end
    if grid.use_mpi
        finite = MPI.Allreduce(finite, MPI.LAND, grid.comm)
        transverse = MPI.Allreduce(transverse, MPI.MAX, grid.comm)
    end
    return finite, transverse
end

function stoker_check(options; nprocs)
    by = isnothing(options.boundary_width) ? 2 : options.boundary_width[2]
    if options.stoker_full
        nx, ttot = 255, 8.0
        # Preserve the original 255x255 case without MPI. Round ny upward for
        # equal y-slabs in the base solver; v1 can use the same global case.
        ny = cld(max(255, 2by * nprocs), nprocs) * nprocs
    else
        nx, ttot = 128, 2.0
        ny = max(4, 2by) * nprocs
    end
    p = merge(default_parameters(; ttot), (; nx, ny, Bs=0.0))
    hm = StokerValidation.solve_middle_depth(p)
    um = 2 * (sqrt(p.g * p.ζi) - sqrt(p.g * hm))
    shock_speed = hm * um / (hm - p.ζo)
    boundary_time = min(p.lx / (2 * sqrt(p.g * p.ζi)), p.lx / (2 * shock_speed))
    p.ttot < boundary_time || error("Stoker final time must precede wall arrival at t=$boundary_time")
    @test abs(StokerValidation.stoker_residual(hm, p)) <= 1e-12
    tolerances = StokerValidation.FULL_STOKER_TOLERANCES
    state, grid = initialize_test_state(p, options)
    try
        if options.stoker_full
            for A in values(state)
                @test eltype(A) === Float64
                @test options.gpu ? A isa Solver.CUDA.CuArray : A isa Array
            end
        end
        initialize_planar_dam_break!(state, grid, p)
        initialize_halos!(state, grid)
        v0 = Solver.volume(state, grid)
        @test v0 > 0
        reference, rg = grid.me == 0 ? SerialReference.initialize_state(p) : (nothing, nothing)
        if grid.me == 0
            preset = options.stoker_full ? "full" : "quick"
            println("Stoker $preset | grid=$(p.nx)x$(p.ny) | final time=$(p.ttot)")
        end
        t = 0.0
        iteration = 0
        min_depth, max_volume_error, max_transverse = Inf, 0.0, 0.0
        while t < p.ttot
            dt = compute_timestep(state, p, grid, t)
            isfinite(dt) && 0 < dt <= p.ttot - t && t + dt > t ||
                error("Invalid timestep $dt at t=$t")
            @test dt > 0
            step!(state, p, grid, dt)
            t += dt
            iteration += 1
            limit = options.stoker_full ? tolerances.relative_volume : 2e-12
            integrity = check_integrity(state, grid, v0; volume_tolerance=limit)
            min_depth = min(min_depth, integrity.hmin)
            max_volume_error = max(max_volume_error, integrity.volume_error)
            if options.stoker_full
                finite, transverse = stoker_finite_and_transverse(state, grid)
                @test finite
                @test transverse <= tolerances.transverse_velocity
                finite || error("Non-finite Stoker state at iteration $iteration, t=$t")
                max_transverse = max(max_transverse, transverse)
            end
            if options.verbose && iteration % p.nvis == 0 && t < p.ttot
                snapshot = gather_state(state, p, grid)
                if grid.me == 0
                    StokerValidation.fill_stoker_reference!(reference, rg, p, hm, t)
                    errors = StokerValidation.stoker_errors(snapshot, reference, grid.dx)
                    @printf("Stoker it=%d t=%.3f min(h)=%.3e volume_rel=%.3e L1rel_h=%.3e L1rel_u=%.3e\n",
                        iteration, t, integrity.hmin, integrity.volume_error,
                        errors.relative_l1_h, errors.relative_l1_u)
                end
            end
        end
        @test t ≈ p.ttot
        result = gather_state(state, p, grid)
        if grid.me == 0
            StokerValidation.fill_stoker_reference!(reference, rg, p, hm, t)
            if options.stoker_full
                errors = StokerValidation.stoker_errors(result, reference, grid.dx)
                @test isfinite(errors.relative_l1_h) && isfinite(errors.relative_l1_u)
                @test errors.relative_l1_h <= tolerances.relative_l1_h
                @test errors.relative_l1_u <= tolerances.relative_l1_u
                @test max_volume_error <= tolerances.relative_volume
                @test max_transverse <= tolerances.transverse_velocity
                @printf("Stoker full FINAL t=%.3f | L1rel_h=%.4f%% (limit %.2f%%), L1rel_u=%.4f%% (limit %.2f%%)\n",
                    t, 100 * errors.relative_l1_h, 100 * tolerances.relative_l1_h,
                    100 * errors.relative_l1_u, 100 * tolerances.relative_l1_u)
                @printf("Linf_h=%.3e Linf_u=%.3e L1_h=%.3e L1_u=%.3e | min(h)=%.3e max_volume_rel=%.3e max|Vy|=%.3e\n",
                    errors.linf_h, errors.linf_u, errors.l1_h, errors.l1_u,
                    min_depth, max_volume_error, max_transverse)
            else
                # Quick preset retains the original depth-jump/plateau-velocity normalization.
                eh = sum(abs, result.h .- reference.h) / length(result.h) / (p.ζi-p.ζo)
                eu = sum(abs, result.Vx .- reference.Vx) / length(result.Vx) / um
                @test eh < 0.05
                @test eu < 0.08
                @test maximum(abs, result.Vy) < 2e-12
                @printf("Stoker normalized mean errors: h=%.4e, Vx=%.4e\n", eh, eu)
            end
        end
    finally
        finalize_grid(grid; finalize_mpi=false)
    end
end

function run_validation(; version, two_dimensional, options, compare_workspace=true)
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
                    regression_checks(p, options; compare_workspace)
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
