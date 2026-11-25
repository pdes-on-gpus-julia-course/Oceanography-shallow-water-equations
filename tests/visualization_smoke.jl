using Test
include(joinpath(@__DIR__, "..", "scripts", "run_case.jl"))
p = merge(default_parameters(; ttot=0.05), (nx=31, ny=36, nvis=1, Bs=0.25))
output = get(ENV, "VISUALIZATION_TEST_OUTPUT", abspath(joinpath(@__DIR__, "..", "videos", "visualization_smoke.mp4")))
run_case(initialize_circular_dam_break!; p, output, do_visu=true)
@test isfile(output)
@test filesize(output) > 0
println("Visualization smoke test saved $output")
