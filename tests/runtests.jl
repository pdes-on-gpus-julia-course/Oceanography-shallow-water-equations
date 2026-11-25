using Test
using Printf
include(joinpath(@__DIR__, "serial_reference.jl"))
include(joinpath(@__DIR__, "..", "src", "ShallowWater2D_xPU_MPI.jl"))
include(joinpath(@__DIR__, "..", "scripts", "initial_conditions.jl"))
include(joinpath(@__DIR__, "..", "scripts", "parameters.jl"))
using .ShallowWater2D_xPU_MPI

# Exercise the actual GPU boundary-first ordering on either backend, even though
# @hide_communication itself is a sequential no-op with Threads.
@eval ShallowWater2D_xPU_MPI begin
    function check_discharge_partition(state, grid)
        nx, ny = size(state.h)
        jlo, jhi, bottom, top = grid.jlo, grid.jhi, grid.bottom, grid.top
        qx, qy = copy(state.qx), copy(state.qy)
        full_x, full_y = copy(qx), copy(qy)
        ranges_q = (1:nx, 1:ny-1, 1:1)
        # Exercise the GPU splitter on CPUs too: @hide_communication skips it there.
        ranges_outer = ParallelStencil.ParallelKernel.get_ranges_outer(grid.boundary_width, ranges_q)
        ranges_inner = ParallelStencil.ParallelKernel.get_ranges_inner(grid.boundary_width, ranges_q)
        @parallel ranges_q update_q!(full_x, full_y, state.Vx, state.Vy, state.h,
            nx, ny, jlo, jhi, bottom, top)
        # Poison the to-be-written rows; stale send values cannot pass this test.
        fill!(view(qx, 2:nx, jlo:jhi), NaN)
        lo = bottom ? jlo + 1 : 2
        hi = top ? jhi : ny
        fill!(view(qy, :, lo:hi), NaN)
        for ranges in ranges_outer
            @parallel ranges update_q!(qx, qy, state.Vx, state.Vy, state.h,
                nx, ny, jlo, jhi, bottom, top)
        end
        # IGG overlap 2 sends cell rows 2 and ny-1; overlap 3 sends face rows 3 and ny-1.
        ready = Array(qx)[:, [2, ny-1]] == Array(full_x)[:, [2, ny-1]] &&
                Array(qy)[:, [3, ny-1]] == Array(full_y)[:, [3, ny-1]]
        for ranges in ranges_inner
            @parallel ranges update_q!(qx, qy, state.Vx, state.Vy, state.h,
                nx, ny, jlo, jhi, bottom, top)
        end
        return ready && Array(qx) == Array(full_x) && Array(qy) == Array(full_y)
    end
end

# The very same suite is run in separate CPU, GPU and MPI Julia processes.
function check_local(state, reference, grid; atol=2e-12, rtol=2e-11)
    largest = 0.0
    for name in (:h, :B, :ζ, :Vx, :Vy, :qx, :qy)
        A, R = Array(getproperty(state, name)), getproperty(reference, name)
        for j in axes(A, 2)
            jg = grid.use_mpi ? grid.offset + j - 1 : j
            # Also verify exchanged ghost rows and the duplicated interface faces.
            if 1 <= jg <= size(R, 2)
                error = maximum(abs, A[:, j] .- R[:, jg])
                largest = max(largest, error)
                @test error <= atol + rtol * maximum(abs, R[:, jg])
            end
        end
    end
    return largest
end

@views function seed_velocity!(state, p, grid)
    # Both signs of advection, nonzero cross terms, and flow near every wall.
    for j in 1:p.ny, i in 2:p.nx
        state.Vx[i, j] = 0.04 * sinpi((i-1)/p.nx) * cospi(2*(j-0.5)/p.ny)
        state.qx[i, j] = max(state.Vx[i, j], 0) * state.h[i-1, j] +
                         min(state.Vx[i, j], 0) * state.h[i, j]
    end
    for j in 2:p.ny, i in 1:p.nx
        state.Vy[i, j] = -0.03 * cospi(2*(i-0.5)/p.nx) * sinpi((j-1)/p.ny)
        state.qy[i, j] = max(state.Vy[i, j], 0) * state.h[i, j-1] +
                         min(state.Vy[i, j], 0) * state.h[i, j]
    end
end

function run_tests()
    p = merge(default_parameters(; ttot=8.0), (nx=parse(Int, get(ENV, "TEST_NX", "31")),
         ny=parse(Int, get(ENV, "TEST_NY", "36")), Bs=0.25))
    use_mpi = parse(Bool, get(ENV, "USE_MPI", "false"))
    hide_communication = parse(Bool, get(ENV, "HIDE_COMMUNICATION", "false"))
    state, grid = initialize_state(p; use_mpi, hide_communication)
    max_error = 0.0
    try
        @testset "Serial equivalence, halos and physical walls" begin
            for (initial_condition!, moving) in (
                (initialize_lake_at_rest!, false),
                (initialize_circular_dam_break!, false),
                (initialize_planar_dam_break!, false),
                (initialize_circular_dam_break!, true))
                # Reset every work array too: the serial wall differences stay zero.
                foreach(A -> fill!(A, 0.0), state)
                reference, reference_grid = SerialReference.initialize_state(p)
                initial_condition!(reference, reference_grid, p)
                initial_condition!(state, grid, p)
                if moving
                    seed_velocity!(reference, p, reference_grid)
                    for name in (:Vx, :Vy, :qx, :qy)
                        R = getproperty(reference, name)
                        A = getproperty(state, name)
                        local_A = [R[i, clamp(grid.use_mpi ? grid.offset+j-1 : j, 1, size(R, 2))]
                                   for i in axes(A, 1), j in axes(A, 2)]
                        copyto!(A, local_A)
                    end
                end
                # Poison MPI halos: the initialization exchange must repair them.
                if use_mpi && grid.nprocs > 1
                    for name in (:h, :Vx, :Vy, :qx, :qy)
                        A = getproperty(state, name)
                        if !grid.bottom
                            fill!(view(A, :, 1:1), -123.0)
                        end
                        if !grid.top
                            fill!(view(A, :, size(A, 2):size(A, 2)), -456.0)
                        end
                    end
                end
                initialize_halos!(state, grid)
                if use_mpi
                    @test ShallowWater2D_xPU_MPI.check_discharge_partition(state, grid)
                end
                max_error = max(max_error, check_local(state, reference, grid))
                v0 = volume(state, grid)
                h0 = copy(reference.h)
                t = 0.0
                t_parallel = 0.0
                for iteration in 1:50
                    dt_ref = SerialReference.compute_timestep(reference, p, reference_grid, t)
                    dt = compute_timestep(state, p, grid, t_parallel)
                    @test isapprox(dt, dt_ref; rtol=2e-12, atol=2e-14)
                    SerialReference.step!(reference, p, reference_grid, dt_ref)
                    step!(state, p, grid, dt)
                    t += dt_ref
                    t_parallel += dt
                    @test isapprox(t_parallel, t; rtol=2e-12, atol=2e-14)
                    max_error = max(max_error, check_local(state, reference, grid))
                    @test isfinite(minimum_depth(state, grid))
                    @test minimum_depth(state, grid) > 0
                    @test abs(volume(state, grid) / v0 - 1) < 2e-12
                    if !use_mpi
                        # Verify every original numerical work array, not just h.
                        for name in keys(reference)
                            @test isapprox(Array(getproperty(state, name)), getproperty(reference, name);
                                           atol=2e-12, rtol=2e-11)
                        end
                    end
                    t >= p.ttot && break
                end
                gathered = gather_state(state, p, grid)
                if grid.me == 0
                    for name in keys(gathered)
                        @test isapprox(getproperty(gathered, name), getproperty(reference, name);
                                       atol=2e-12, rtol=2e-11)
                    end
                    @test all(iszero, gathered.Vx[[1, end], :])
                    @test all(iszero, gathered.Vy[:, [1, end]])
                    @test all(iszero, gathered.qx[[1, end], :])
                    @test all(iszero, gathered.qy[:, [1, end]])
                    if initial_condition! === initialize_lake_at_rest!
                        @test maximum(abs, gathered.h .- h0) < 2e-12
                        @test maximum(abs, gathered.Vx) < 2e-12
                        @test maximum(abs, gathered.Vy) < 2e-12
                    end
                end
            end
        end
        if use_mpi
            max_error = ShallowWater2D_xPU_MPI.MPI.Allreduce(max_error, ShallowWater2D_xPU_MPI.MPI.MAX, grid.comm)
        end
        grid.me == 0 && @printf("Maximum field difference from original serial solver: %.3e\n", max_error)
    finally
        finalize_grid(grid)
    end
end

run_tests()
