# Extra v1 correctness check, included automatically by tests/runtests_v1.jl.
# Extracts the actual update_q! kernel body and executes it with explicit scalar
# indices on CPU arrays, without expanding ParallelStencil's launch macro.
# For fixed grids/widths and reproducible signed velocities, compares a full
# update with boundary-first execution: send rows/columns must already match
# before the interior runs, and complete arrays must match after it finishes.
# This tests index partitioning for communication hiding, not actual MPI transfers,
# GPU execution or overlap speed. Its fixed cases are independent of runner flags.

using Test
using Random

# Test the actual kernel body without MPI/CUDA dependencies. Supply the two
# indices explicitly rather than expanding ParallelStencil's launch macro.
source = Meta.parseall(read(joinpath(@__DIR__, "..", "..", "src", "ShallowWater2D_xPU_MPI_v1.jl"), String))
function find_discharge_kernel(ex)
    ex isa Expr || return nothing
    ex.head in (:error, :incomplete) && error(ex)
    if ex.head == :macrocall && ex.args[1] == Symbol("@parallel_indices")
        fn = ex.args[end]
        if fn.head == :function && fn.args[1].args[1] == :update_q!
            return deepcopy(fn)
        end
    end
    for arg in ex.args
        found = find_discharge_kernel(arg)
        isnothing(found) || return found
    end
    return nothing
end
kernel = find_discharge_kernel(source)
isnothing(kernel) && error("Discharge kernel not found")
push!(kernel.args[1].args, :ix, :iy)
eval(kernel)

Random.seed!(123)
@testset "Boundary-first discharge sends, v1" begin
    for (nx, ny, bx, by) in ((6, 6, 2, 2), (11, 13, 2, 2), (15, 12, 3, 4))
        h = 1 .+ rand(nx, ny)
        vx, vy = randn(nx + 1, ny), randn(nx, ny + 1)
        full_x, full_y = zeros(nx + 1, ny), zeros(nx, ny + 1)
        boundary_x, boundary_y = copy(full_x), copy(full_y)
        launch(qx, qy, i, j) = update_q!(qx, qy, vx, vy, h,
            nx, ny, 2, nx - 1, 2, ny - 1, false, false, false, false, i, j)
        for j in 1:ny-1, i in 1:nx-1
            launch(full_x, full_y, i, j)
        end
        for j in 1:ny-1, i in 1:nx-1
            if i <= bx || i >= nx-bx || j <= by || j >= ny-by
                launch(boundary_x, boundary_y, i, j)
            end
        end
        # Overlap-three normal faces send index 3; cell-aligned fields send 2.
        @test boundary_x[[3, nx-1], 2:ny-1] == full_x[[3, nx-1], 2:ny-1]
        @test boundary_x[2:nx, [2, ny-1]] == full_x[2:nx, [2, ny-1]]
        @test boundary_y[[2, nx-1], 2:ny] == full_y[[2, nx-1], 2:ny]
        @test boundary_y[2:nx-1, [3, ny-1]] == full_y[2:nx-1, [3, ny-1]]
        for j in by+1:ny-1-by, i in bx+1:nx-1-bx
            launch(boundary_x, boundary_y, i, j)
        end
        @test boundary_x == full_x
        @test boundary_y == full_y
    end
end
